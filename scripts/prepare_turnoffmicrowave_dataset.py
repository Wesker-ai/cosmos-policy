#!/usr/bin/env python3
"""Create a clean RoboCasa dataset view for TurnOffMicrowave only."""

from __future__ import annotations

import argparse
import os
import pickle
import shutil
from pathlib import Path


TASK_CLASS = "TurnOffMicrowave"
TASK_GROUP = "kitchen_microwave"
TASK_DESCRIPTION = "press the stop button on the microwave"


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
        default=Path("/workspace/RoboCasa-Cosmos-Policy-TurnOffMicrowave"),
        help="Filtered dataset root to create.",
    )
    parser.add_argument(
        "--copy",
        action="store_true",
        help="Copy HDF5 files instead of creating symlinks.",
    )
    return parser.parse_args()


def ensure_clean_link_or_copy(src: Path, dst: Path, copy: bool) -> None:
    if not src.exists():
        raise FileNotFoundError(src)

    if dst.exists() or dst.is_symlink():
        return

    dst.parent.mkdir(parents=True, exist_ok=True)
    if copy:
        if src.is_dir():
            shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)
    else:
        rel_src = os.path.relpath(src, start=dst.parent)
        dst.symlink_to(rel_src, target_is_directory=src.is_dir())


def filter_t5_embeddings(source_root: Path, dest_root: Path) -> None:
    source_path = source_root / "success_only" / "t5_embeddings.pkl"
    dest_path = dest_root / "success_only" / "t5_embeddings.pkl"
    if not source_path.exists():
        raise FileNotFoundError(source_path)

    with source_path.open("rb") as f:
        embeddings = pickle.load(f)

    if TASK_DESCRIPTION not in embeddings:
        available = "\n".join(sorted(str(key) for key in embeddings.keys()))
        raise KeyError(
            f"Missing T5 embedding for {TASK_DESCRIPTION!r}. Available commands:\n{available}"
        )

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    with dest_path.open("wb") as f:
        pickle.dump({TASK_DESCRIPTION: embeddings[TASK_DESCRIPTION]}, f)


def main() -> None:
    args = parse_args()
    source_root = args.source_root.resolve()
    dest_root = args.dest_root.resolve()

    demo_src = source_root / "success_only" / TASK_GROUP / TASK_CLASS
    demo_dst = dest_root / "success_only" / TASK_GROUP / TASK_CLASS
    rollout_src = source_root / "all_episodes" / TASK_CLASS
    rollout_dst = dest_root / "all_episodes" / TASK_CLASS

    ensure_clean_link_or_copy(demo_src, demo_dst, copy=args.copy)
    ensure_clean_link_or_copy(rollout_src, rollout_dst, copy=args.copy)
    filter_t5_embeddings(source_root, dest_root)

    print(f"Created filtered dataset: {dest_root}")
    print(f"Task class: {TASK_CLASS}")
    print(f"Task description: {TASK_DESCRIPTION}")


if __name__ == "__main__":
    main()
