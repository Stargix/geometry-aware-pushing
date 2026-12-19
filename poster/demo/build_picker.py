"""Build the offline demo page: pick a tool, a path and an object, and watch one recorded push.

The clips (about 2 GB of MP4s and stills, recorded by ``scripts/render_demo.py`` into
``outputs/demo`` on UCloud) stay outside the repository. This script reads their ``index.json``,
embeds it in ``picker.html`` and writes the result as ``index.html`` into the clip folder, so the
page opens from disk (file://) with no server and no network:

    python poster/demo/build_picker.py C:/Users/fim/demo_clips/demo

It refuses to write if a clip named in the index is missing from the folder.
"""

import argparse
import json
import sys
from pathlib import Path

TEMPLATE = Path(__file__).with_name("picker.html")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("clips", type=Path, help="Folder with index.json and the clips")
    parser.add_argument("--out", type=Path, help="Page to write (default: CLIPS/index.html)")
    args = parser.parse_args()

    index = json.loads((args.clips / "index.json").read_text(encoding="utf-8"))
    clips = {}
    missing = []
    for key, c in index["clips"].items():
        entry = {"skipped": True} if c.get("skipped") else {
            "outcome": c["outcome"], "video": c["video"], "still": c["still"],
            "measured": c.get("measured"),
        }
        for name in (entry.get("video"), entry.get("still")):
            if name and not (args.clips / name).exists():
                missing.append(name)
        clips[key] = entry
    if missing:
        sys.exit(f"{len(missing)} files named in index.json are missing, e.g. {missing[:3]}")

    data = {
        "tools": index["tools"],
        "objects": index["objects"],
        "showcase": index["showcase"],
        "clips": clips,
    }
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    html = TEMPLATE.read_text(encoding="utf-8").replace("/*DATA*/null", payload, 1)
    out = args.out or args.clips / "index.html"
    out.write_text(html, encoding="utf-8", newline="\n")
    videos = sum(1 for c in clips.values() if "video" in c)
    print(f"{out}: {len(clips)} clips ({videos} with video), {len(data['tools'])} tools, {len(html) / 1024:.0f} KB")


if __name__ == "__main__":
    main()
