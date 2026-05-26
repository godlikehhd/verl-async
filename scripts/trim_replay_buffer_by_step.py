#!/usr/bin/env python3
"""Trim a replay_buffer pkl to trajectories with global_steps <= max_step."""

from __future__ import annotations

import argparse
import os
import sys

from verl import DataProto


def _trajectory_global_step(batch: DataProto) -> int | None:
    if batch.batch is not None and "global_steps" in batch.batch:
        return int(batch.batch["global_steps"].min().item())
    if "global_steps" in batch.meta_info:
        return int(batch.meta_info["global_steps"])
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Source replay_buffer_*.pkl")
    parser.add_argument("--output", required=True, help="Output replay_buffer_<max_step>.pkl")
    parser.add_argument("--max-step", type=int, required=True, help="Keep batches with global_steps <= this")
    args = parser.parse_args()

    data = DataProto.load_from_disk(args.input)
    batch_sizes = data.meta_info.get("trajectory_pool_batch_sizes")
    if not batch_sizes:
        print("Missing trajectory_pool_batch_sizes; cannot trim by step.", file=sys.stderr)
        sys.exit(1)

    offset = 0
    kept: list[DataProto] = []
    for batch_size in batch_sizes:
        batch = data.slice(offset, offset + batch_size)
        offset += batch_size
        step = _trajectory_global_step(batch)
        if step is None or step <= args.max_step:
            kept.append(batch)

    if not kept:
        print(f"No trajectories with global_steps <= {args.max_step}", file=sys.stderr)
        sys.exit(1)

    out = DataProto.concat(kept)
    out.meta_info["trajectory_pool_batch_sizes"] = [len(b) for b in kept]
    os.makedirs(os.path.dirname(os.path.abspath(args.output)) or ".", exist_ok=True)
    out.save_to_disk(args.output)
    print(f"Saved {len(kept)} trajectory batches to {args.output} (max_step={args.max_step})")


if __name__ == "__main__":
    main()
