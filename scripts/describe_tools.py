"""Tabulate shape descriptors of the protocol's tools (or any generator seeds).

Per-tool evaluation results are later compared against these numbers to see for
which kinds of tools a policy works. Writes a JSON list when ``--out`` is given.
"""

import argparse
import json
from pathlib import Path

from effector_geometry.descriptors import tool_descriptors
from effector_geometry.protocol import (
    HELD_OUT_TOOLS,
    TRAINING_TOOLS,
    UNSEEN_FAMILY_TOOLS,
    protocol_tool,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tool-seeds",
        type=int,
        nargs="*",
        help="Generator seeds (default: protocol training and held-out tools)",
    )
    parser.add_argument(
        "--include-unseen",
        action="store_true",
        help="Include protocol v3 unseen-family tools (seeds 300-307) in the default list",
    )
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.out is not None and args.out.exists():
        parser.error(f"Refusing to overwrite: {args.out}")
    seeds = args.tool_seeds
    if seeds is None:
        seeds = [*TRAINING_TOOLS, *HELD_OUT_TOOLS]
        if args.include_unseen:
            seeds.extend(UNSEEN_FAMILY_TOOLS)
    rows = []
    print("seed  set       route      bends head        parts length lever tip-off tip-w  mass")
    for seed in seeds:
        row = tool_descriptors(protocol_tool(seed))
        row["set"] = (
            "held-out"
            if seed in HELD_OUT_TOOLS
            else "unseen"
            if seed in UNSEEN_FAMILY_TOOLS
            else "training"
            if seed in TRAINING_TOOLS
            else "-"
        )
        rows.append(row)
        print(
            f"{seed:<5d} {row['set']:<9s} {row['route']:<10s} {row['bends']:5d} "
            f"{row['head']:<11s} {row['parts']:5d} {row['length'] * 100:5.1f} "
            f"{row['lever_arm'] * 100:5.1f} {row['tip_offset'] * 100:7.1f} "
            f"{row['tip_width'] * 100:5.1f} {row['mass'] * 1000:5.0f}"
        )
    print("lengths, lever arms, tip offset and tip width in cm; mass in g")
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rows, indent=2) + "\n")
        print(f"Descriptors written to {args.out}")


if __name__ == "__main__":
    main()
