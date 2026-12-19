"""Record one push per test tool for the interactive demo: an MP4, a still and an index.

The demo page (poster/demo) lets a visitor pick a tool, and an object, and watch the policy
push. This script records those pushes. Every clip is one episode of ``render_rollouts.rollout``
(same simulation, camera and drawing of the path and the disk's trail) without the text bar:
the page shows the labels. A clip is fixed by its policy, path, object and tool, and nothing is
chosen after seeing an outcome: all of them are set below, before any clip exists.

Clips, in the order they are recorded (a job that runs out of time still has the first ones):

1. ``final`` on the curve of the evaluation set (case 0), all 96 test tools
2. ``final`` on the straight path (case 0), all 96 test tools
3. ``varied`` on the path turned by 90 degrees (case 0), all 96 test tools
4. ``final`` on the same 90-degree path, the 12 showcase tools (it almost never succeeds)
5. ``varied`` on the curve, the 12 showcase tools (its small cost on the usual paths)
6. ``final`` with each of protocol v11's nine objects (``OBJECT_PROBES``: smaller and larger
   disk, lighter and heavier, slippery and grippy, square, rectangle, hexagon) on the curve,
   then on the straight path, all 96 test tools. The policy never observes the object: it
   was trained on the 3 cm, 100 g disk only. As in the evaluation, a tool whose start would
   touch the object is not recorded (its entry says so).

The 96 tools are protocol v5's 48 test tools (``SCALING_TEST_TOOLS``) and v12's 48 new tools
with their 8 controls (``NOVEL_EVAL_TOOLS``). ``final`` is v10's critic + curriculum policy,
training seed 2, the best seed on the 48 test tools (89.7, 90.9, 87.6 %); ``varied`` is v16's
varied-path policy, training seed 3, the best seed on the protocol paths with the same
90-degree success as seed 2 (88.2 against 85.0 %; 74.6 against 75.4 %). Both are given as
checkpoint paths, so this script does not pick runs itself.

Each clip's entry in ``index.json`` gives the episode's outcome and, when the saved evaluation
of that checkpoint, tool and scenario file exists (``--eval-root``), the measured success on
that kind of path over its 128 episodes (for an object, the saved v11 probe evaluation; it
exists for the 48 test tools). A single episode shows behaviour, not a success rate.

With ``--states`` every clip also gets its 3D motion (``scene_export.py``) in ``OUT/3d``, from
the same episode as its video, for the page's rotatable view; its entry names the file
(``scene3d``). Clips recorded earlier without it are not recorded again (that would replace
their videos): give such a run a new ``--out``. ``--clips`` restricts a run to clip names
matching shell patterns (a pilot).

``--states-only`` records the 3D motion and the outcome without drawing any frame: no video,
no still. A clip's episode is repeatable (same seed, one world; the 3D pilot re-recorded 15
clips with byte-identical videos and the same outcomes), so its 3D motion recorded this way
belongs to the video recorded earlier. Copy ``OUT/3d`` next to those videos;
``poster/demo/build_picker.py`` finds the files by clip name.

Existing clips are kept: run the script again to finish an interrupted recording. Several jobs
can record into the same folder at once, each with its own ``--shard K/N`` (clip number modulo
N): every clip's entry is its own file in ``meta/``, and ``index.json`` is rebuilt from them
after each clip (written under a temporary name, then renamed).

    python scripts/render_demo.py --panda-xml PANDA --paths PATH_EVAL.json \\
        --new-paths NEW_PATHS.json --final CKPT --varied CKPT --eval-root outputs/eval \\
        --out outputs/demo
"""

import argparse
import fnmatch
import json
import os
import sys
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render_rollouts as rr  # noqa: E402  (sets the EGL defaults before MuJoCo is imported)
from scene_export import SceneRecorder  # noqa: E402
from effector_geometry.mjlab_scene import mesh_parts, start_posture, validate_start  # noqa: E402
from effector_geometry.paths import load_scenarios  # noqa: E402
from effector_geometry.probes import OBJECT_PROBES, PROBES, probe_object  # noqa: E402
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
    """(policy, path kind, object probe or None, tool) in recording order."""
    order = [("final", "curve", None, t) for t in TOOLS]
    order += [("final", "straight", None, t) for t in TOOLS]
    order += [("varied", "turned_90", None, t) for t in TOOLS]
    order += [("final", "turned_90", None, t) for t in SHOWCASE]
    order += [("varied", "curve", None, t) for t in SHOWCASE]
    for kind in ("curve", "straight"):
        order += [("final", kind, o, t) for o in OBJECT_PROBES for t in TOOLS]
    return order


def clip_key(policy, kind, obj, tool):
    """File stem of a clip; the standard disk keeps the names of the first recording."""
    middle = f"_{obj.removeprefix('object_')}" if obj else ""
    return f"{policy}_{kind}{middle}_{tool}"


def touches_start(panda_xml, tool, obj):
    """True if the tool at its start pose would touch this object (not evaluated either)."""
    sim_tool = mesh_parts(protocol_tool(tool))
    try:
        validate_start(panda_xml, sim_tool, start_posture(panda_xml, sim_tool), probe_object(obj))
    except ValueError:
        return True
    return False


def write_json(path, data):
    """Write through a temporary file and a rename, so a reader never sees half a file."""
    # A random name: jobs on other machines can have the same process ID.
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    tmp.write_text(json.dumps(data, indent=1))
    os.replace(tmp, path)


def measured(root, checkpoint, tool, scenarios, kind, obj=None):
    """Success of the saved evaluation on this kind of path, as (rate, episodes), or None."""
    if root is None:
        return None
    name = f"{checkpoint.parent.name}_{checkpoint.stem}_tool{tool}_{scenarios.stem}"
    name += f"_probe-{obj}" if obj else ""  # as run.sh names a probe's result folder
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
    parser.add_argument("--shard", default="0/1", help="K/N: record only clips whose number is K modulo N")
    parser.add_argument("--steps", type=int, default=rr.STEPS, help="Shorter only for testing")
    parser.add_argument("--states", action="store_true", help="Also record each clip's 3D motion")
    parser.add_argument("--states-only", action="store_true", help="Only the 3D motion: no video or still")
    parser.add_argument("--clips", help="Comma-separated name patterns, e.g. 'final_curve_7*' (pilot)")
    args = parser.parse_args()
    args.states = args.states or args.states_only
    # rollout() reads these from its arguments, as render_rollouts.py passes them.
    args.distance, args.azimuth, args.elevation = 0.9, 230.0, -28.0
    shard, shards = (int(x) for x in args.shard.split("/"))
    if not 0 <= shard < shards:
        parser.error(f"--shard {args.shard}: need 0 <= K < N")

    checkpoints = {"final": args.final, "varied": args.varied}
    for label, path in checkpoints.items():
        if not path.is_file():
            parser.error(f"--{label}: no checkpoint at {path}")
    scenario_files = {"straight": args.paths, "curve": args.paths, "turned_90": args.new_paths}
    scenarios = {kind: load_scenarios(f)["families"][kind][CASE] for kind, f in scenario_files.items()}

    import imageio.v2 as imageio
    from PIL import Image

    meta = args.out / "meta"
    meta.mkdir(parents=True, exist_ok=True)
    index_file = args.out / "index.json"
    # The first recording kept its entries in index.json only: give each its own file.
    if index_file.exists():
        for key, entry in json.loads(index_file.read_text())["clips"].items():
            if not (meta / f"{key}.json").exists() and (args.out / entry["video"]).exists():
                write_json(meta / f"{key}.json", {"object": None, **entry})
    index = dict(
        format=2,
        seed=args.seed,
        case=CASE,
        checkpoints={k: str(v) for k, v in checkpoints.items()},
        scenarios={k: str(v) for k, v in scenario_files.items()},
        tools={str(t): {"name": protocol_tool(t).topology.split(":")[-1].replace("_", " "),
                        "bends": protocol_tool(t).topology.split(":")[-2], "group": GROUPS[t]}
               for t in TOOLS},
        showcase=list(SHOWCASE),
        objects={"": "the training disk: 3 cm radius, 3 cm tall, 100 g",
                 **{o.removeprefix("object_"): PROBES[o] for o in OBJECT_PROBES}},
    )  # fmt: skip

    def done(key):
        """True if this clip is recorded, or known to be left out."""
        entry = meta / f"{key}.json"
        if not entry.exists():
            return False
        data = json.loads(entry.read_text())
        if data.get("skipped"):
            return True
        files = ("scene3d",) if args.states_only else ("video", "still", "scene3d") if args.states else ("video", "still")
        return all(f in data and (args.out / data[f]).exists() for f in files)

    patterns = [p.strip() for p in args.clips.split(",")] if args.clips else None

    def wanted(key):
        return patterns is None or any(fnmatch.fnmatchcase(key, p) for p in patterns)

    def write_index():
        index["clips"] = {f.stem: json.loads(f.read_text()) for f in sorted(meta.glob("*.json"))}
        write_json(index_file, index)  # after every clip: safe to stop

    recorded = 0
    order = [c for c in clips() if wanted(clip_key(*c))]
    if not order:
        parser.error(f"--clips {args.clips}: no clip matches")
    for number, (policy, kind, obj, tool) in enumerate(order, 1):
        key = clip_key(policy, kind, obj, tool)
        if (number - 1) % shards != shard or done(key):
            continue
        if args.limit is not None and recorded >= args.limit:
            break
        entry = {"policy": policy, "path": kind, "object": obj and obj.removeprefix("object_"),
                 "tool": tool}  # fmt: skip
        if obj and touches_start(args.panda_xml, tool, obj):
            write_json(meta / f"{key}.json", {**entry, "skipped": "the tool would touch the object at its start"})
            write_index()
            print(f"[{number}/{len(order)}] {key}: not recorded, the tool would touch the object", flush=True)
            continue
        video, still = args.out / f"{key}.mp4", args.out / f"{key}.jpg"
        if args.states_only:
            start = time.time()
            states = SceneRecorder()
            _, outcome = rr.rollout(args, checkpoints[policy], scenarios[kind], tool, obj, states=states, render=False)
            size = states.write(args.out, key, fps=50 / rr.FRAME_EVERY)
            rate = measured(args.eval_root, checkpoints[policy], tool, scenario_files[kind], kind, obj)
            write_json(meta / f"{key}.json", {
                **entry, "outcome": outcome,
                "measured": None if rate is None else {"success": rate[0], "episodes": rate[1]},
                "scene3d": f"3d/{key}.js",
            })  # fmt: skip
            write_index()
            recorded += 1
            print(f"[{number}/{len(order)}] {key}: {outcome}, 3D only, {time.time() - start:.0f} s, "
                  f"{size / 1e3:.0f} kB", flush=True)
            continue
        if video.exists():  # recorded before without 3D: never replace a video
            print(f"[{number}/{len(order)}] {key}: video exists without 3D, left as it is", flush=True)
            continue
        start = time.time()
        states = SceneRecorder() if args.states else None
        frames, outcome = rr.rollout(args, checkpoints[policy], scenarios[kind], tool, obj, states=states)
        imageio.mimwrite(video, frames, fps=50 // rr.FRAME_EVERY, quality=7, macro_block_size=1)
        Image.fromarray(frames[0]).save(still, quality=85)
        scene = {}
        if states is not None:
            size = states.write(args.out, key, fps=50 / rr.FRAME_EVERY)
            scene = {"scene3d": f"3d/{key}.js"}
        rate = measured(args.eval_root, checkpoints[policy], tool, scenario_files[kind], kind, obj)
        write_json(meta / f"{key}.json", {
            **entry, "outcome": outcome,
            "measured": None if rate is None else {"success": rate[0], "episodes": rate[1]},
            "video": video.name, "still": still.name, **scene,
        })  # fmt: skip
        write_index()
        recorded += 1
        took = time.time() - start
        extra = f", 3D {size / 1e3:.0f} kB" if states is not None else ""
        print(f"[{number}/{len(order)}] {key}: {outcome}, measured {rate}, {took:.0f} s{extra}", flush=True)
    write_index()
    mine = [clip_key(*c) for n, c in enumerate(order) if n % shards == shard]
    missing = [k for k in mine if not done(k)]
    print(f"Shard {args.shard}: {len(mine) - len(missing)} of {len(mine)} clips done in {args.out}, "
          f"missing {len(missing)}; {len(index['clips'])} of {len(order)} in all")  # fmt: skip


if __name__ == "__main__":
    main()
