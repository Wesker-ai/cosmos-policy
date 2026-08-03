#!/usr/bin/env python3
"""Create a TurnOffMicrowave dataset view containing one ordered scene block.

The released image HDF5 files in this workspace do not carry layout/style ids.
This script therefore builds a reproducible single-scene approximation by taking
one contiguous block from the sorted demos and rollout episodes.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import re
import shutil
from pathlib import Path

import h5py


TASK_CLASS = "TurnOffMicrowave"
TASK_GROUP = "kitchen_microwave"
TASK_DESCRIPTION = "press the stop button on the microwave"
EP_RE = re.compile(r"--ep=(\d+)--")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-root",
        type=Path,
        default=Path("/workspace/RoboCasa-Cosmos-Policy"),
        help="Original RoboCasa-Cosmos-Policy dataset root.",
    )
    parser.add_argument(
        "--dest-root",
        type=Path,
        default=Path("/workspace/RoboCasa-Cosmos-Policy-TurnOffMicrowave-Scene0"),
        help="Filtered single-scene dataset root to create.",
    )
    parser.add_argument(
        "--scene-index",
        type=int,
        default=0,
        help="Contiguous block index to keep. With --scene-size 10, index 0 keeps items 0-9.",
    )
    parser.add_argument(
        "--scene-size",
        type=int,
        default=10,
        help="Number of demos/rollouts to keep for the selected scene block.",
    )
    parser.add_argument(
        "--copy-rollouts",
        action="store_true",
        help="Copy rollout HDF5 files instead of symlinking them.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Remove an existing destination before creating the dataset.",
    )
    return parser.parse_args()


def select_block(items: list, scene_index: int, scene_size: int) -> list:
    if scene_index < 0:
        raise ValueError(f"scene-index must be non-negative, got {scene_index}")
    if scene_size <= 0:
        raise ValueError(f"scene-size must be positive, got {scene_size}")
    start = scene_index * scene_size
    end = start + scene_size
    selected = items[start:end]
    if not selected:
        raise ValueError(
            f"No items selected for scene_index={scene_index}, scene_size={scene_size}; "
            f"available items={len(items)}"
        )
    return selected


def demo_key_index(key: str) -> int:
    return int(key.split("_")[1])


def rollout_file_index(path: Path) -> int:
    match = EP_RE.search(path.name)
    if match is None:
        return 10**9
    return int(match.group(1))


def copy_attrs(src, dst) -> None:
    for key, value in src.attrs.items():
        dst.attrs[key] = value


def write_filtered_demo_hdf5(
    src_path: Path,
    dst_path: Path,
    selected_demo_keys: list[str],
    scene_index: int,
    scene_size: int,
) -> None:
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(src_path, "r") as src, h5py.File(dst_path, "w") as dst:
        copy_attrs(src, dst)
        dst.attrs["single_scene_index"] = scene_index
        dst.attrs["single_scene_size"] = scene_size
        dst.attrs["single_scene_selection_method"] = "contiguous_sorted_episode_block_no_scene_metadata_available"
        if "data" not in src:
            raise KeyError(f"Missing 'data' group in demo file: {src_path}")
        dst_data = dst.create_group("data")
        copy_attrs(src["data"], dst_data)
        dst_data.attrs["single_scene_index"] = scene_index
        dst_data.attrs["single_scene_size"] = scene_size
        for demo_key in selected_demo_keys:
            src.copy(src[f"data/{demo_key}"], dst_data, name=demo_key)
            dst_data[demo_key].attrs["single_scene_index"] = scene_index
            dst_data[demo_key].attrs["single_scene_size"] = scene_size
            dst_data[demo_key].attrs["single_scene_selection_method"] = (
                "contiguous_sorted_episode_block_no_scene_metadata_available"
            )


def link_or_copy_file(src: Path, dst: Path, copy_file: bool) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        return
    if copy_file:
        shutil.copy2(src, dst)
    else:
        rel_src = os.path.relpath(src, start=dst.parent)
        dst.symlink_to(rel_src)


def stamp_rollout_scene_attrs(path: Path, scene_index: int, scene_size: int) -> None:
    with h5py.File(path, "a") as f:
        f.attrs["single_scene_index"] = scene_index
        f.attrs["single_scene_size"] = scene_size
        f.attrs["single_scene_selection_method"] = "contiguous_sorted_episode_block_no_scene_metadata_available"


def filter_t5_embeddings(source_root: Path, dest_root: Path) -> None:
    source_path = source_root / "success_only" / "t5_embeddings.pkl"
    dest_path = dest_root / "success_only" / "t5_embeddings.pkl"
    if not source_path.exists():
        raise FileNotFoundError(source_path)

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with source_path.open("rb") as f:
            embeddings = pickle.load(f)
        if TASK_DESCRIPTION not in embeddings:
            raise KeyError(f"Missing T5 embedding for {TASK_DESCRIPTION!r}")
        with dest_path.open("wb") as f:
            pickle.dump({TASK_DESCRIPTION: embeddings[TASK_DESCRIPTION]}, f)
    except ModuleNotFoundError:
        # T5 embeddings are torch tensors, so plain Python environments without
        # torch cannot unpickle them. Copying the full file is still safe: the
        # dataloader only indexes the command present in this filtered dataset.
        shutil.copy2(source_path, dest_path)


def main() -> None:
    args = parse_args()
    source_root = args.source_root.resolve()
    dest_root = args.dest_root.resolve()

    if args.overwrite and dest_root.exists():
        shutil.rmtree(dest_root)

    demo_dir = source_root / "success_only" / TASK_GROUP / TASK_CLASS
    rollout_dir = source_root / "all_episodes" / TASK_CLASS
    demo_files = sorted(demo_dir.glob("*/*.hdf5"))
    rollout_files = sorted(rollout_dir.glob("*/*.hdf5"), key=rollout_file_index)

    if len(demo_files) != 1:
        raise ValueError(f"Expected exactly one demo HDF5 file under {demo_dir}, found {len(demo_files)}")
    if not rollout_files:
        raise ValueError(f"No rollout HDF5 files found under {rollout_dir}")

    demo_src = demo_files[0]
    with h5py.File(demo_src, "r") as f:
        demo_keys = sorted(f["data"].keys(), key=demo_key_index)
    selected_demo_keys = select_block(demo_keys, args.scene_index, args.scene_size)
    selected_rollout_files = select_block(rollout_files, args.scene_index, args.scene_size)

    demo_dst = dest_root / "success_only" / TASK_GROUP / TASK_CLASS / demo_src.parent.name / demo_src.name
    write_filtered_demo_hdf5(
        demo_src,
        demo_dst,
        selected_demo_keys,
        scene_index=args.scene_index,
        scene_size=args.scene_size,
    )

    for src in selected_rollout_files:
        rel = src.relative_to(source_root / "all_episodes" / TASK_CLASS)
        dst = dest_root / "all_episodes" / TASK_CLASS / rel
        link_or_copy_file(src, dst, copy_file=args.copy_rollouts)
        if args.copy_rollouts:
            stamp_rollout_scene_attrs(dst, scene_index=args.scene_index, scene_size=args.scene_size)

    filter_t5_embeddings(source_root, dest_root)

    manifest = {
        "source_root": str(source_root),
        "dest_root": str(dest_root),
        "task_class": TASK_CLASS,
        "task_description": TASK_DESCRIPTION,
        "scene_index": args.scene_index,
        "scene_size": args.scene_size,
        "selection_method": "contiguous_sorted_episode_block_no_scene_metadata_available",
        "selected_demo_keys": selected_demo_keys,
        "selected_rollout_files": [str(path.relative_to(source_root)) for path in selected_rollout_files],
    }
    manifest_path = dest_root / "single_scene_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    print(f"Created single-scene dataset: {dest_root}")
    print(f"Selected demos: {len(selected_demo_keys)}")
    print(f"Selected rollouts: {len(selected_rollout_files)}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
