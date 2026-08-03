#!/usr/bin/env python3
import argparse
import math
from typing import Any

import torch

from cosmos_policy._src.predict2.utils.model_loader import load_model_from_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Runtime verification for LoRA checkpoint loading.")
    parser.add_argument(
        "--config",
        default="cosmos_predict2_2b_480p_robocasa_lora_single_gpu__inference",
        help="Experiment config name used for inference.",
    )
    parser.add_argument(
        "--ckpt_path",
        required=True,
        help="Checkpoint path. For local DCP inference this should point to the `model/` subdirectory.",
    )
    parser.add_argument(
        "--config_file",
        default="cosmos_policy/config/config.py",
        help="Config router file.",
    )
    parser.add_argument(
        "--device",
        default="cuda:0" if torch.cuda.is_available() else "cpu",
        help="Device used to load the model.",
    )
    return parser.parse_args()


def to_float(value: torch.Tensor) -> float:
    return float(value.detach().float().cpu().item())


def get_default_adapter_name(module: Any) -> str | None:
    # PEFT stores LoRA adapters in dict-like containers keyed by adapter name.
    if not hasattr(module, "lora_A"):
        return None
    adapter_names = list(module.lora_A.keys())
    return adapter_names[0] if adapter_names else None


def summarize_lora_params(model: torch.nn.Module) -> dict[str, Any]:
    lora_param_count = 0
    lora_nonzero_count = 0
    lora_abs_sum = 0.0
    lora_sq_sum = 0.0

    for name, param in model.named_parameters():
        if "lora_" not in name:
            continue
        data = param.detach().float()
        lora_param_count += data.numel()
        lora_nonzero_count += int((data != 0).sum().item())
        lora_abs_sum += float(data.abs().sum().item())
        lora_sq_sum += float((data * data).sum().item())

    return {
        "lora_param_count": lora_param_count,
        "lora_nonzero_count": lora_nonzero_count,
        "lora_abs_sum": lora_abs_sum,
        "lora_l2_norm": math.sqrt(lora_sq_sum),
    }


def probe_module_forward_delta(model: torch.nn.Module, device: torch.device) -> dict[str, Any]:
    # Probe the first LoRA-wrapped linear layer and compare:
    # 1) wrapped module output
    # 2) base_layer output
    # If the delta is non-zero, LoRA is active in forward.
    for module_name, module in model.named_modules():
        if not (hasattr(module, "base_layer") and hasattr(module, "lora_A") and hasattr(module, "lora_B")):
            continue

        base_layer = getattr(module, "base_layer")
        if not hasattr(base_layer, "in_features"):
            continue

        adapter_name = get_default_adapter_name(module)
        if adapter_name is None:
            continue

        weight = getattr(base_layer, "weight", None)
        dtype = weight.dtype if weight is not None else torch.float32
        x = torch.randn(2, base_layer.in_features, device=device, dtype=dtype)

        module.eval()
        with torch.no_grad():
            wrapped_out = module(x)
            base_out = base_layer(x)
            diff_norm = float((wrapped_out - base_out).detach().float().norm().item())

            lora_a = module.lora_A[adapter_name].weight.detach().float()
            lora_b = module.lora_B[adapter_name].weight.detach().float()

        return {
            "module_name": module_name,
            "adapter_name": adapter_name,
            "forward_delta_norm": diff_norm,
            "lora_A_nonzero": int((lora_a != 0).sum().item()),
            "lora_B_nonzero": int((lora_b != 0).sum().item()),
            "lora_A_norm": float(lora_a.norm().item()),
            "lora_B_norm": float(lora_b.norm().item()),
        }

    raise RuntimeError("No LoRA-wrapped module was found in the loaded model.")


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)

    model, config = load_model_from_checkpoint(
        experiment_name=args.config,
        s3_checkpoint_dir=args.ckpt_path,
        config_file=args.config_file,
        load_ema_to_reg=False,
        to_device=str(device),
    )
    model.eval()

    use_lora = bool(getattr(model.config, "use_lora", False))
    print(f"use_lora={use_lora}")
    print(f"lora_rank={getattr(model.config, 'lora_rank', None)}")
    print(f"lora_alpha={getattr(model.config, 'lora_alpha', None)}")
    print(f"lora_target_modules={getattr(model.config, 'lora_target_modules', None)}")

    summary = summarize_lora_params(model)
    print(f"lora_param_count={summary['lora_param_count']}")
    print(f"lora_nonzero_count={summary['lora_nonzero_count']}")
    print(f"lora_abs_sum={summary['lora_abs_sum']:.6f}")
    print(f"lora_l2_norm={summary['lora_l2_norm']:.6f}")

    probe = probe_module_forward_delta(model, device)
    print(f"probe_module={probe['module_name']}")
    print(f"probe_adapter={probe['adapter_name']}")
    print(f"probe_forward_delta_norm={probe['forward_delta_norm']:.6f}")
    print(f"probe_lora_A_nonzero={probe['lora_A_nonzero']}")
    print(f"probe_lora_B_nonzero={probe['lora_B_nonzero']}")
    print(f"probe_lora_A_norm={probe['lora_A_norm']:.6f}")
    print(f"probe_lora_B_norm={probe['lora_B_norm']:.6f}")

    if not use_lora:
        raise SystemExit("Verification failed: config.use_lora is False.")
    if summary["lora_param_count"] == 0:
        raise SystemExit("Verification failed: no LoRA parameters were found in the loaded model.")
    if summary["lora_nonzero_count"] == 0:
        raise SystemExit("Verification failed: all LoRA parameters are zero after loading.")
    if probe["forward_delta_norm"] == 0:
        raise SystemExit("Verification failed: probed LoRA module does not change the forward output.")

    print("verification=PASS")


if __name__ == "__main__":
    main()
