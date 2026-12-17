"""Record one push per test tool for the interactive demo: an MP4, a still and an index.

The demo page (poster/demo) lets a visitor pick a tool and watch the policy push with it. This
script records those pushes. Every clip is one episode of ``render_rollouts.rollout`` (same
simulation, camera and drawing of the path and the disk's trail) without the text bar: the
page shows the labels. A clip is fixed by its policy, tool and path, and nothing is chosen
after seeing an outcome: the tools, paths and policies are set below, before any clip exists.

Clips, in the order they are recorded (a job that runs out of time still has the first ones):

1. ``final`` on the curve of the evaluation set (case 0), all 96 test tools
2. ``final`` on the straight path (case 0), all 96 test tools
3. ``varied`` on the path turned by 90 degrees (case 0), all 96 test tools
4. ``final`` on the same 90-degree path, the 12 showcase tools (it almost never succeeds)
5. ``varied`` on the curve, the 12 showcase tools (its small cost on the usual paths)

The 96 tools are protocol v5's 48 test tools (``SCALING_TEST_TOOLS``) and v12's 48 new tools
with their 8 controls (``NOVEL_EVAL_TOOLS``). ``final`` is v10's critic + curriculum policy,
training seed 2, the best seed on the 48 test tools (89.7, 90.9, 87.6 %); ``varied`` is v16's
varied-path policy, training seed 3, the best seed on the protocol paths with the same
90-degree success as seed 2 (88.2 against 85.0 %; 74.6 against 75.4 %). Both are given as
checkpoint paths, so this script does not pick runs itself.

Each clip's entry in ``index.json`` gives the episode's outcome and, when the saved evaluation
of that checkpoint, tool and scenario file exists (``--eval-root``), the measured success on
that kind of path over its 128 episodes. A single episode shows behaviour, not a success rate.

Existing clips are kept: run the script again to finish an interrupted recording.

    python scripts/render_demo.py --panda-xml PANDA --paths PATH_EVAL.json \\
        --new-paths NEW_PATHS.json --final CKPT --varied CKPT --eval-root outputs/eval \\
        --out outputs/demo
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render_rollouts as rr  # noqa: E402  (sets the EGL defaults before MuJoCo is imported)
from effector_geometry.paths import load_scenarios  # noqa: E402
from effector_geometry.protocol import (  # noqa: E402
    CONFIRMATION_HELD_OUT_TOOLS,
    CONFIRMATION_NEW_FAMILY_TOOLS,
    CONFIRMATION_UNSEEN_TOOLS,
    HELD_OUT_TOOLS,
    NOVEL_EVAL_TOOLS,
    NOVEL_GROUPS,
    SCALING_TEST_TOOLS,
    UNSEEN_FAMILY_TOOLS,
    protocol_tool,
)

TOOLS = SCALING_TEST_TOOLS + NOVEL_EVAL_TOOLS
# One of each kind, fixed before any clip was recorded: four of the 48 test tools, the two
# rakes (the weakest new tools), and six other new tools of different families.
SHOWCASE = (203, 304, 402, 603, 7100, 7202, 7203, 7400, 7500, 7700, 7801, 7811)
CASE = 0  # first path of each kind in the evaluation set

GROUPS = {
    **{t: "held-out" for t in HELD_OUT_TOOLS + CONFIRMATION_HELD_OUT_TOOLS},
    **{t: "hammer or hook" for t in UNSEEN_FAMILY_TOOLS + CONFIRMATION_UNSEEN_TOOLS},
    **{t: "fork" for t in CONFIRMATION_NEW_FAMILY_TOOLS},
    **{t: {"Control": "control", "New heads": "new head", "New structure": "new structure",
           "Everyday tools": "everyday object"}[g] for g, ts in NOVEL_GROUPS.items() for t in ts},
}  # fmt: skip


def clips():
    """(policy, path kind, tool) in recording order."""
    order = [("final", "curve", t) for t in TOOLS]
    order += [("final", "straight", t) for t in TOOLS]
    order += [("varied", "turned_90", t) for t in TOOLS]
    order += [("final", "turned_90", t) for t in SHOWCASE]
    order += [("varied", "curve", t) for t in SHOWCASE]
    return order


def measured(root, checkpoint, tool, scenarios, kind):
    """Success of the saved evaluation on this kind of path, as (rate, episodes), or None."""
    if root is None:
        return None
    name = f"{checkpoint.parent.name}_{checkpoint.stem}_tool{tool}_{scenarios.stem}"
    found = sorted(root.glob(f"{name}_2*/results.json"))
    if not found:
        return None
    families = json.loads(found[-1].read_text())["families"]
    if kind not in families:
        return None
    success = families[kind]["success"]
    return sum(success) / len(success), len(success)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--panda-xml", type=Path, required=True)
    parser.add_argument("--paths", type=Path, required=True, help="Evaluation set: straight and curve")
    parser.add_argument("--new-paths", type=Path, required=True, help="Protocol v14's kinds of path, same seed")
    parser.add_argument("--final", type=Path, required=True, help="v10 critic + curriculum, seed 2")
    parser.add_argument("--varied", type=Path, required=True, help="v16 varied paths, seed 3")
    parser.add_argument("--eval-root", type=Path, help="Saved evaluations (outputs/eval)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=123, help="Simulation seed of every clip")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--limit", type=int, help="Record at most this many new clips (testing)")
    parser.add_argument("--steps", type=int, default=rr.STEPS, help="Shorter only for testing")
    args = parser.parse_args()
    # rollout() reads these from its arguments, as render_rollouts.py passes them.
    args.distance, args.azimuth, args.elevation = 0.9, 230.0, -28.0

    checkpoints = {"final": args.final, "varied": args.varied}
    for label, path in checkpoints.items():
        if not path.is_file():
            parser.error(f"--{label}: no checkpoint at {path}")
    scenario_files = {"straight": args.paths, "curve": args.paths, "turned_90": args.new_paths}
    scenarios = {kind: load_scenarios(f)["families"][kind][CASE] for kind, f in scenario_files.items()}

    import imageio.v2 as imageio
    from PIL import Image

    args.out.mkdir(parents=True, exist_ok=True)
    index_file = args.out / "index.json"
    index = json.loads(index_file.read_text()) if index_file.exists() else {"clips": {}}
    index.update(
        format=1,
        seed=args.seed,
        case=CASE,
        checkpoints={k: str(v) for k, v in checkpoints.items()},
        scenarios={k: str(v) for k, v in scenario_files.items()},
        tools={str(t): {"name": protocol_tool(t).topology.split(":")[-1].replace("_", " "),
                        "bends": protocol_tool(t).topology.split(":")[-2], "group": GROUPS[t]}
               for t in TOOLS},
        showcase=list(SHOWCASE),
    )  # fmt: skip

    recorded = 0
    order = clips()
    for number, (policy, kind, tool) in enumerate(order, 1):
        key = f"{policy}_{kind}_{tool}"
        video, still = args.out / f"{key}.mp4", args.out / f"{key}.jpg"
        if key in index["clips"] and video.exists() and still.exists():
            continue
        if args.limit is not None and recorded >= args.limit:
            break
        start = time.time()
        frames, outcome = rr.rollout(args, checkpoints[policy], scenarios[kind], tool, None)
        imageio.mimwrite(video, frames, fps=50 // rr.FRAME_EVERY, quality=7, macro_block_size=1)
        Image.fromarray(frames[0]).save(still, quality=85)
        rate = measured(args.eval_root, checkpoints[policy], tool, scenario_files[kind], kind)
        index["clips"][key] = {
            "policy": policy, "path": kind, "tool": tool, "outcome": outcome,
            "measured": None if rate is None else {"success": rate[0], "episodes": rate[1]},
            "video": video.name, "still": still.name,
        }  # fmt: skip
        index_file.write_text(json.dumps(index, indent=1))  # after every clip: safe to stop
        recorded += 1
        took = time.time() - start
        print(f"[{number}/{len(order)}] {key}: {outcome}, measured {rate}, {took:.0f} s", flush=True)
    missing = [f"{p}_{k}_{t}" for p, k, t in order if f"{p}_{k}_{t}" not in index["clips"]]
    print(f"{len(order) - len(missing)} of {len(order)} clips in {args.out}; missing {len(missing)}")


if __name__ == "__main__":
    main()
