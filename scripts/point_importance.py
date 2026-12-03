"""Which parts of the tool a PointNet policy's shape code comes from (protocol v6).

PointNet max-pools each of its feature channels over the points, so every channel
of the pooled vector is decided by one point: that channel's winner. The points
that win at least one channel are the cloud's critical points (Qi et al., CVPR
2017); the shape code depends only on them. For each checkpoint and tool this
counts the channels won by points on the head, on the support (neck and segments)
and within ``probes.TIP_REGION_DEPTH`` of the tip, and divides each share of wins
by that region's share of the points: an enrichment above 1 means the region
decides more of the code than its size suggests. Max-pooling favours extreme
points even without training (the tip lies at the largest z), so ``--untrained``
randomly initialized encoders of the same layout are scored as the reference: what
training changed is a checkpoint's enrichment against theirs.

The clouds are the policy's evaluation input: ``--draws`` draws of the encoder's
point count from the tool's dense surface sample, as training draws them (without
the training noise), the tool as simulated in multi-tool training (mesh parts).
A region that wins channels shapes the code; whether the policy acts on it is the
region probes' question (evaluate_path.py --probe cloud_head etc.). Runs on CPU,
no simulator needed.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

REGIONS = ("head", "support", "tip")


def encoder_from_checkpoint(path: Path):
    """The PointNetEncoder of a PointNet policy checkpoint (feed-forward or recurrent)."""
    from effector_geometry.geometry_encoder import PointNetEncoder

    payload = torch.load(str(path), map_location="cpu", weights_only=False)
    candidates = [payload] + [v for v in payload.values() if isinstance(v, dict)]
    for state in candidates:
        weights = {k[len("encoder."):]: v for k, v in state.items()
                   if isinstance(k, str) and k.startswith("encoder.")}  # fmt: skip
        if weights:
            first = weights["point_mlp.0.weight"]
            dims = tuple(
                weights[k].shape[0] for k in sorted(weights, key=_layer_index)
                if k.startswith("point_mlp.") and k.endswith(".weight") and weights[k].dim() == 2
            )  # fmt: skip
            latent = weights["projection.0.weight"].shape[0]
            encoder = PointNetEncoder(
                in_channels=first.shape[1], point_mlp_dims=dims, latent_dim=latent
            )
            encoder.load_state_dict(weights)
            return encoder.eval()
    raise ValueError(f"{path} holds no PointNet encoder (keys 'encoder.*')")


def _layer_index(key: str) -> int:
    return int(key.split(".")[1])


def winners(encoder, cloud: np.ndarray) -> np.ndarray:
    """Channels won per point: ``(points,)`` counts summing to the pooled channel count."""
    with torch.no_grad():
        per_point = encoder.point_mlp(torch.from_numpy(cloud).float())  # (points, channels)
    won = per_point.argmax(dim=0).numpy()
    return np.bincount(won, minlength=len(cloud))


def region_shares(counts: np.ndarray, head: np.ndarray, tip: np.ndarray) -> dict:
    """Share of points and of won channels per region, and their ratio (enrichment)."""
    masks = {"head": head, "support": ~head, "tip": tip}
    total = counts.sum()
    out = {}
    for name, mask in masks.items():
        points = float(mask.mean())
        wins = float(counts[mask].sum() / total) if total else float("nan")
        out[name] = {
            "point_share": points,
            "win_share": wins,
            "enrichment": wins / points if points > 0 else float("nan"),
        }
    out["critical_points"] = int((counts > 0).sum())
    return out


def tool_importance(encoder, tool, draws: int, seed: int, count: int = 64) -> dict:
    """Region shares for one tool, averaged over ``draws`` clouds of ``count`` points."""
    from effector_geometry.geometry_encoder import AUGMENT_BANK_POINTS
    from effector_geometry.probes import surface_regions

    bank, head, tip = surface_regions(tool, AUGMENT_BANK_POINTS)
    channels = encoder.in_channels
    rng = np.random.default_rng([seed, tool.seed])
    per_draw = []
    for _ in range(draws):
        pick = rng.choice(len(bank), count, replace=False)
        counts = winners(encoder, bank[pick, :channels])
        per_draw.append(region_shares(counts, head[pick], tip[pick]))
    mean = {
        name: {k: float(np.nanmean([d[name][k] for d in per_draw])) for k in per_draw[0][name]}
        for name in REGIONS
    }
    mean["critical_points"] = float(np.mean([d["critical_points"] for d in per_draw]))
    return mean


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("checkpoints", nargs="+", type=Path, help="PointNet policy checkpoints")
    parser.add_argument("--tool-seeds", type=int, nargs="+", help="Default: the 48 test tools")
    parser.add_argument("--draws", type=int, default=32, help="Clouds per tool")
    parser.add_argument("--count", type=int, default=64, help="Points per cloud (the policy's)")
    parser.add_argument("--seed", type=int, default=5005)
    parser.add_argument(
        "--untrained",
        type=int,
        default=5,
        help="Randomly initialized encoders scored as the reference",
    )
    parser.add_argument("--out", type=Path, required=True, help="JSON with every table")
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"Refusing to overwrite: {args.out}")
    if args.draws <= 0:
        parser.error("--draws must be positive")

    from effector_geometry.mjlab_scene import mesh_parts
    from effector_geometry.protocol import SCALING_TEST_TOOLS, protocol_tool

    seeds = args.tool_seeds or list(SCALING_TEST_TOOLS)
    tools = {s: mesh_parts(protocol_tool(s)) for s in seeds}
    report = {"draws": args.draws, "tools": seeds, "checkpoints": {}, "untrained": []}
    print("Share of PointNet channels won per region / share of points there (enrichment);")
    print(f"mean over {len(seeds)} tools and {args.draws} clouds each.\n")
    print(f"{'checkpoint':<60s}" + "".join(f"{r:>22s}" for r in REGIONS) + f"{'critical':>10s}")

    def score(encoder, label):
        per_tool = {
            s: tool_importance(encoder, tools[s], args.draws, args.seed, args.count) for s in seeds
        }
        overall = {
            name: {
                k: float(np.nanmean([per_tool[s][name][k] for s in seeds]))
                for k in ("point_share", "win_share", "enrichment")
            }  # fmt: skip
            for name in REGIONS
        }
        overall["critical_points"] = float(np.mean([per_tool[s]["critical_points"] for s in seeds]))
        cells = "".join(
            f"{overall[r]['win_share'] * 100:7.1f}/{overall[r]['point_share'] * 100:4.1f}%"
            f" ({overall[r]['enrichment']:.2f})" for r in REGIONS
        )  # fmt: skip
        print(f"{label[-58:]:<60s}{cells}{overall['critical_points']:10.1f}")
        return {"overall": overall, "per_tool": per_tool}

    encoder = None
    for path in args.checkpoints:
        encoder = encoder_from_checkpoint(path)
        report["checkpoints"][str(path)] = score(encoder, path.parent.name)
    # Max-pooling favours extreme points (the tip lies at the largest z), so an
    # untrained encoder of the same layout is the reference a trained one is read against.
    from effector_geometry.geometry_encoder import PointNetEncoder

    for i in range(args.untrained):
        torch.manual_seed(i)
        random = PointNetEncoder(
            in_channels=encoder.in_channels,
            point_mlp_dims=tuple(
                m.out_features for m in encoder.point_mlp if isinstance(m, torch.nn.Linear)
            ),  # fmt: skip
            latent_dim=encoder.latent_dim,
        ).eval()
        report["untrained"].append(score(random, f"untrained encoder {i}"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nTables written to {args.out}")


if __name__ == "__main__":
    main()
