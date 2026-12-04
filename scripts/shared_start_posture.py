"""The shared start posture of the start_shared probes (protocol v7 and v8).

Every tool normally starts from its own posture: the standard one when it fits,
else the standard one with the mount raised until the tool's lowest point clears
the disk reset region (``mjlab_scene.start_posture``). The raised start shows the
policy how long the tool is. This script computes one posture for all the tools of
``protocol.POSTURE_PROBE_TOOLS`` (converted to meshes, as evaluation simulates
them): the mount raised by the largest lift any of them needs. It checks that
every tool clears the floor and the disk there, and records, per tool, the lift it
needs, how far the shared start sits above its own (``extra_lift_m``: what a policy
reading the start would take as extra length) and whether its own start is raised.
The largest lift among the 256 training tools tells whether the shared start lies
beyond every start seen in training.

--within-training (protocol v8, probe ``start_shared_in_range``): in v7 the shared
start lay above every training start, so all policies, the control too, met a start
they had never seen. Here only the probe tools whose own lift is at most the largest
training lift set the shared start (so it lies within the training starts); the
others cannot start there and are listed as ``excluded`` (not evaluated).

evaluate_path.py --probe <the JSON's probe> --start-posture reads the JSON written here.
"""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--panda-xml", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="JSON to write")
    parser.add_argument("--within-training", action="store_true",
                        help="cap the shared start at the largest training start "
                        "(probe start_shared_in_range; taller tools excluded)")  # fmt: skip
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"Refusing to overwrite: {args.out}")

    from effector_geometry.mjlab_scene import (
        _standard_mount,
        mesh_parts,
        required_lift,
        shared_start_posture,
        validate_start,
    )
    from effector_geometry.panda import PUSHING_START_JOINTS
    from effector_geometry.protocol import (
        ANALYSIS_BANK,
        POSTURE_PROBE_TOOLS,
        SCALING_ARMS,
        protocol_tool,
    )

    tools = [mesh_parts(protocol_tool(s)) for s in POSTURE_PROBE_TOOLS]
    mount = _standard_mount(args.panda_xml, tools[0])[4:]
    training = {s: required_lift(args.panda_xml, mesh_parts(protocol_tool(s)), mount)
                for s in SCALING_ARMS[ANALYSIS_BANK]}  # fmt: skip
    cap = max(training.values()) if args.within_training else float("inf")
    needs = {tool.seed: required_lift(args.panda_xml, tool, mount) for tool in tools}
    excluded = [tool.seed for tool in tools if needs[tool.seed] > cap]
    tools = [tool for tool in tools if needs[tool.seed] <= cap]
    posture, lift = shared_start_posture(args.panda_xml, tools)
    per_tool = []
    for tool in tools:
        validate_start(args.panda_xml, tool, posture)  # every tool clears floor and disk
        try:
            validate_start(args.panda_xml, tool, PUSHING_START_JOINTS)
            raised = False
        except ValueError:
            raised = True
        need = needs[tool.seed]
        per_tool.append({"seed": tool.seed, "required_lift_m": need, "extra_lift_m": lift - need,
                         "own_start_raised": raised})  # fmt: skip
    longest = max(per_tool, key=lambda t: t["required_lift_m"])
    report = {
        "probe": "start_shared_in_range" if args.within_training else "start_shared",
        "joints": posture,
        "lift_m": lift,
        "standard_mount_height_m": float(mount[0][2]),
        "training_max_lift_m": max(training.values()),
        "training_raised": sum(v > 0 for v in training.values()),
        "tools": per_tool,
        "own_start_raised": [t["seed"] for t in per_tool if t["own_start_raised"]],
        "excluded": excluded,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    n_raised = len(report["own_start_raised"])
    print(f"Shared start: mount raised {lift * 100:.1f} cm above the standard posture "
          f"(set by tool {longest['seed']}); {n_raised} of {len(tools)} tools normally "
          "start raised.")  # fmt: skip
    print(f"Training ({ANALYSIS_BANK}): {report['training_raised']} of {len(training)} tools start "
          f"raised, by at most {report['training_max_lift_m'] * 100:.1f} cm.")  # fmt: skip
    if args.within_training:
        print(f"Capped at the largest training start: {len(excluded)} tools need more and are "
              f"not evaluated: {excluded}")  # fmt: skip
    print(f"Written to {args.out}")


if __name__ == "__main__":
    main()
