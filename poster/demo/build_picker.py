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

``--compact OUT`` writes a 3D-only copy instead (about 50 MB rather than 2.4 GB, easy to copy or
host): ``OUT/index.html`` with a small thumbnail of each tool, and ``OUT/3d/`` with one file per
policy, path and object holding all its clips, plus one file with every mesh. Poses are stored as
16-bit steps from frame to frame (positions to 0.2 mm), compressed; the page unpacks them with the
browser's ``DecompressionStream``:

    python poster/demo/build_picker.py C:/Users/fim/demo_clips/demo --compact C:/Users/fim/demo_clips/demo3d_compact
"""

import argparse
import base64
import io
import json
import os
import re
import subprocess
import sys
import zlib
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


def read_call(path: Path) -> list:
    """The arguments of a ``DEMO3D.clip(...)`` or ``DEMO3D.mesh(...)`` file."""
    text = path.read_text(encoding="utf-8").strip()
    return json.loads("[" + text[text.index("(") + 1:text.rindex(")")] + "]")


def pack_file(name: str, header: dict, binary: bytes) -> str:
    """A script that hands ``name`` its compressed header (JSON) and binary data to the page."""
    head = json.dumps(header, separators=(",", ":")).encode()
    blob = zlib.compress(len(head).to_bytes(4, "little") + head + binary, 9)
    return f'DEMO3D.pack({json.dumps(name)},"{base64.b64encode(blob).decode()}");\n'


def pack_poses(data: dict) -> bytes:
    """Poses as int16 steps between frames, one channel after another, low bytes then high bytes.

    Positions in units of 0.2 mm (a disk knocked away can travel over 4 m), quaternions times
    32767. Steps wrap around like int16, and the page adds them up the same way, so the quantized
    values come back exactly.
    """
    import numpy as np

    frames, bodies = data["frames"], data["bodies"]
    p = np.frombuffer(base64.b64decode(data["poses"]), "<f4").reshape(frames, bodies, 7)
    if np.abs(p[..., :3]).max() >= 6.5:
        sys.exit("A body is more than 6.5 m from the origin: positions do not fit in int16")
    q = np.empty(p.shape, np.int32)
    q[..., :3] = np.round(p[..., :3] * 5e3)
    q[..., 3:] = np.round(p[..., 3:] * 32767)
    steps = np.diff(q, axis=0, prepend=0).astype("<i2").transpose(1, 2, 0).copy()
    return steps.view(np.uint8).reshape(-1, 2).T.tobytes()


def thumbnail(path: Path) -> str:
    """A small JPEG of a still as a data URL."""
    from PIL import Image

    image = Image.open(path).convert("RGB")
    image.thumbnail((200, 200))
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=72, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def build_compact(source: Path, out: Path, clips: dict) -> dict:
    """Write the 3D-only copy's data files into ``out/3d``; return the page's clip entries."""
    (out / "3d").mkdir(parents=True, exist_ok=True)
    groups, entries, thumbs, hashes = {}, {}, {}, set()
    for key, c in clips.items():
        if "still" in c:
            tool = key.rsplit("_", 1)[1]
            if tool not in thumbs or key.startswith("final_curve_") and key.count("_") == 2:
                thumbs[tool] = c["still"]  # prefer the training disk on the curve, as in the full page
        if c.get("skipped"):
            entries[key] = {"skipped": True}
            continue
        if "scene3d" not in c:
            continue  # no 3D motion recorded: the compact copy leaves the clip out
        group = key.rsplit("_", 1)[0]
        groups.setdefault(group, []).append(key)
        entries[key] = {"outcome": c["outcome"], "measured": c.get("measured"), "scene3d": f"3d/{group}.js"}

    for group, keys in sorted(groups.items()):
        header, binary = {}, bytearray()
        for key in keys:
            _, data = read_call(source / clips[key]["scene3d"])
            hashes.update(g["mesh"] for g in data["geoms"] if g.get("mesh"))
            poses = pack_poses(data)
            header[key] = {**{k: v for k, v in data.items() if k != "poses"}, "poses": [len(binary), len(poses)]}
            binary += poses
        (out / "3d" / f"{group}.js").write_text(pack_file(group, header, bytes(binary)), encoding="utf-8", newline="\n")

    header, binary = {}, bytearray()
    for digest in sorted(hashes):
        _, vertices, faces = read_call(source / "3d" / f"mesh_{digest}.js")
        v, f = base64.b64decode(vertices), base64.b64decode(faces)
        header[digest] = [len(binary), len(v), len(binary) + len(v), len(f)]
        binary += v + f
    (out / "3d" / "meshes.js").write_text(pack_file("meshes", header, bytes(binary)), encoding="utf-8", newline="\n")

    entries["__thumbs__"] = {t: thumbnail(source / s) for t, s in thumbs.items()}
    return entries


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("clips", type=Path, help="Folder with index.json and the clips")
    parser.add_argument("--out", type=Path, help="Page to write (default: CLIPS/index.html)")
    parser.add_argument("--compact", type=Path, metavar="OUT",
                        help="Write a 3D-only copy (no videos) into this new folder instead")
    args = parser.parse_args()
    if args.compact and args.compact.resolve() == args.clips.resolve():
        parser.error("--compact needs a folder of its own, not the clip folder")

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
    out = args.out or args.clips / "index.html"
    if args.compact:
        entries = build_compact(args.clips, args.compact, clips)
        data["thumbs"] = entries.pop("__thumbs__")
        data["clips"] = clips = entries
        data["compact"] = True
        out = args.compact / "index.html"
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    html = TEMPLATE.read_text(encoding="utf-8").replace("/*DATA*/null", payload, 1)
    with_3d = sum(1 for c in clips.values() if "scene3d" in c)
    html = html.replace("/*VIEWER3D*/", bundle_viewer() if with_3d else "", 1)
    out.write_text(html, encoding="utf-8", newline="\n")
    videos = sum(1 for c in clips.values() if "video" in c)
    print(f"{out}: {len(clips)} clips ({videos} with video, {with_3d} with 3D), "
          f"{len(data['tools'])} tools, {len(html) / 1024:.0f} KB")
    if args.compact:
        total = sum(f.stat().st_size for f in args.compact.rglob("*") if f.is_file())
        print(f"{args.compact}: {sum(1 for _ in args.compact.rglob('*.*'))} files, {total / 1e6:.1f} MB in all")


if __name__ == "__main__":
    main()
