"""Search for a static contact pose; this does not validate a push."""

import argparse
import json
from pathlib import Path

from effector_geometry import generate
from effector_geometry.panda import panda_model
from effector_geometry.reachability import find_contact_pose


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panda-xml", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--candidates", type=int, default=6)
    args = parser.parse_args()
    tool = generate(args.seed)
    print(
        json.dumps(
            find_contact_pose(panda_model(args.panda_xml, tool), tool, candidates=args.candidates),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
