"""Build the offline demo page: pick a tool, a path and an object, and watch one recorded push.

The clips (about 2 GB of MP4s and stills, recorded by ``scripts/render_demo.py`` into
``outputs/demo`` on UCloud) stay outside the repository. This script reads their ``index.json``,
embeds it in ``picker.html`` and writes the result as ``index.html`` into the clip folder, so the
page opens from disk (file://) with no server and no network:

    python poster/demo/build_picker.py C:/Users/fim/demo_clips/demo

It refuses to write if a clip named in the index is missing from the folder.

When clips have 3D motion (``render_demo.py --states``, or ``--states-only`` with its ``3d``
folder copied next to the videos: ``3d/<clip>.js``), the
page gets a rotatable 3D view: ``viewer3d.js`` is bundled with three.js by esbuild, both from
``lecture/node_modules`` (``npm install`` in ``lecture``), and inlined, so it still works offline.
"""

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

TEMPLATE = Path(__file__).with_name("picker.html")
VIEWER = Path(__file__).with_name("viewer3d.js")
NODE_MODULES = Path(__file__).resolve().parents[2] / "lecture" / "node_modules"


def bundle_viewer() -> str:
    """viewer3d.js and three.js as one script that defines window.Viewer3D."""
    esbuild = NODE_MODULES / "esbuild" / "bin" / "esbuild"
    if not esbuild.exists():
        sys.exit(f"3D clips need esbuild and three: run npm install in {NODE_MODULES.parent}")
    result = subprocess.run(
        ["node", str(esbuild), str(VIEWER), "--bundle", "--minify", "--format=iife",
         "--global-name=Viewer3D", "--target=es2020"],
        capture_output=True, text=True, encoding="utf-8",
        env={**os.environ, "NODE_PATH": str(NODE_MODULES)}, check=False,
    )  # fmt: skip
    if result.returncode:
        sys.exit(result.stderr)
    return result.stdout.replace("</script", "<\\/script")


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
        if c.get("scene3d"):
            entry["scene3d"] = c["scene3d"]
        elif "video" in entry and (args.clips / "3d" / f"{key}.js").exists():
            entry["scene3d"] = f"3d/{key}.js"  # recorded later with --states-only, copied here
        for name in (entry.get("video"), entry.get("still"), entry.get("scene3d")):
            if name and not (args.clips / name).exists():
                missing.append(name)
        if entry.get("scene3d") and (args.clips / entry["scene3d"]).exists():
            text = (args.clips / entry["scene3d"]).read_text(encoding="utf-8")
            for digest in set(re.findall(r'"mesh":"([0-9a-f]+)"', text)):
                if not (args.clips / "3d" / f"mesh_{digest}.js").exists():
                    missing.append(f"3d/mesh_{digest}.js")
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
    with_3d = sum(1 for c in clips.values() if "scene3d" in c)
    html = html.replace("/*VIEWER3D*/", bundle_viewer() if with_3d else "", 1)
    out = args.out or args.clips / "index.html"
    out.write_text(html, encoding="utf-8", newline="\n")
    videos = sum(1 for c in clips.values() if "video" in c)
    print(f"{out}: {len(clips)} clips ({videos} with video, {with_3d} with 3D), "
          f"{len(data['tools'])} tools, {len(html) / 1024:.0f} KB")


if __name__ == "__main__":
    main()
