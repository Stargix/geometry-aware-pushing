"""Generate reproducible assets, inspect them, or re-run validation."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

from .generator import generate
from .geometry import sample_surface
from .mjcf import inspection_xml, tool_xml
from .model import ALL_SHAPES, COMPOSED_SHAPES, GeneratorConfig, Tool
from .splits import build_splits, default_split_specs


def sample(args):
    from .validation import validate

    if args.count <= 0:
        raise ValueError("count must be positive")
    if args.points <= 0 or args.seed < 0:
        raise ValueError("points must be positive and seed must be non-negative")
    cfg = GeneratorConfig(
        heads=tuple(args.heads or COMPOSED_SHAPES),
        max_segments=args.max_segments,
    )
    out = args.out.resolve()
    # Refuse to overwrite an existing asset bank, including changed configurations.
    out.mkdir(parents=True, exist_ok=True)
    if (out / "manifest.json").exists() or any(out.glob("seed_*")):
        raise FileExistsError(f"Asset bank already exists: {out}; choose a new --out")
    entries = []
    for seed in range(args.seed, args.seed + args.count):
        tool = generate(seed, cfg)
        checks = validate(tool)
        folder = out / f"seed_{seed:06d}"
        folder.mkdir()
        tool.save(folder / "design.json")
        (folder / "tool.xml").write_text(tool_xml(tool), encoding="utf-8")
        (folder / "scene.xml").write_text(inspection_xml(tool), encoding="utf-8")
        points, normals, part_ids = sample_surface(tool, args.points, seed + 1_000_003)
        np.savez_compressed(
            folder / "surface.npz",
            points=points,
            normals=normals,
            part_ids=part_ids,
            frame="mount",
            units="metres",
        )
        (folder / "validation.json").write_text(json.dumps(checks, indent=2) + "\n")
        entries.append(
            {
                "seed": seed,
                "directory": folder.name,
                "digest": tool.digest,
                "topology": tool.topology,
                "parts": len(tool.parts),
            }
        )
        print(
            f"seed={seed} topology={tool.topology} parts={len(tool.parts)} mass={checks['compound_mass_kg']:.3f}kg",
            flush=True,
        )
    (out / "manifest.json").write_text(
        json.dumps({"schema_version": 1, "tools": entries}, indent=2) + "\n"
    )
    print(out / "manifest.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("sample", help="Export a new seeded bank; refuses overwrites")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--count", type=int, default=12)
    p.add_argument(
        "--heads",
        choices=ALL_SHAPES,
        nargs="+",
        help="Terminal geometry; composed mode combines it with independently sampled supports",
    )
    p.add_argument("--max-segments", type=int, default=4)
    p.add_argument("--points", type=int, default=1024)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser(
        "splits",
        help="Export reproducible train, test_seen, and test_unseen tool splits",
    )
    p.add_argument("--train-count", type=int, default=64)
    p.add_argument("--seen-count", type=int, default=24)
    p.add_argument("--unseen-count", type=int, default=24)
    p.add_argument("--train-seed", type=int, default=1000)
    p.add_argument("--seen-seed", type=int, default=5000)
    p.add_argument("--unseen-seed", type=int, default=9000)
    p.add_argument("--max-segments", type=int, default=4)
    p.add_argument("--points", type=int, default=1024)
    p.add_argument("--panda-xml", type=Path, help="Filter tools against initial Panda posture")
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("gallery", help="Render an exported bank using MuJoCo")
    p.add_argument("directory", type=Path)
    p.add_argument("--columns", type=int, default=4)
    p = sub.add_parser("view", help="Native MuJoCo viewer: drag to orbit, scroll to zoom")
    p.add_argument("--design", type=Path, required=True)
    p = sub.add_parser("check", help="Compile and verify a design")
    p.add_argument("--design", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "sample":
        sample(args)
    elif args.command == "splits":
        specs = default_split_specs(
            train_count=args.train_count,
            seen_count=args.seen_count,
            unseen_count=args.unseen_count,
            train_seed=args.train_seed,
            seen_seed=args.seen_seed,
            unseen_seed=args.unseen_seed,
        )
        manifest = build_splits(
            args.out,
            specs=specs,
            points=args.points,
            max_segments=args.max_segments,
            panda_xml=args.panda_xml,
        )
        for name, data in manifest["splits"].items():
            print(
                f"split={name} count={data['count']} families={data['family_counts']}",
                flush=True,
            )
        print(args.out.resolve() / "splits_manifest.json")
    elif args.command == "gallery":
        if sys.platform.startswith("linux"):
            os.environ.setdefault("MUJOCO_GL", "egl")
        from .preview import gallery

        if args.columns <= 0:
            parser.error("--columns must be positive")
        print(gallery(args.directory, columns=args.columns))
    elif args.command == "check":
        from .validation import validate

        print(json.dumps(validate(Tool.load(args.design)), indent=2))
    else:
        import mujoco
        import mujoco.viewer

        model = mujoco.MjModel.from_xml_string(inspection_xml(Tool.load(args.design)))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        mujoco.viewer.launch(model, data)


if __name__ == "__main__":
    main()
