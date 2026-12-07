"""Data of the slide "Which tools favour which policy?": tools200.json.

    python lecture/data/make_ranges.py outputs/analysis_v6/tool_rows.csv

Per analysis tool (6000-6199) its shape and the success of the three 256-tool policies
(protocol v6), and per range of each shape parameter the mean success with 95 % bootstrap
intervals of the pairwise differences (resampling tools and each policy's seeds). The v12
tools give the same ranges for v10's best policy (novel_results.json, means only).
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np

from effector_geometry.descriptors import tool_descriptors
from effector_geometry.protocol import ANALYSIS_TOOLS, protocol_tool

HERE = Path(__file__).parent
POLICIES = {"mp": "memory_pointnet", "px": "pointnet64_xyz", "me": "memory"}
PARAMETERS = {  # label, unit, upper edges of the ranges
    "length": ("length", "cm", (8, 13, 17, 21)),
    "lever": ("lever arm", "cm", (4, 7, 10, 13)),
    "tip": ("tip offset", "cm", (1.5, 4, 7, 9)),
    "width": ("tip width", "cm", (3.5, 4.5, 5.5, 7)),
    "mass": ("mass", "g", (60, 85, 115, 215)),
}
SUPPORTS = ("straight or none", "curved", "1 bend", "2 bends", "3 bends")


def shape(tool):
    d = tool_descriptors(protocol_tool(tool))
    bends = d["bends"]
    support = SUPPORTS[1 + bends if bends else int(d["route"] == "curved")]
    return {"length": round(100 * d["length"], 1), "lever": round(100 * d["lever_arm"], 1),
            "tip": round(100 * d["tip_offset"], 1), "width": round(100 * d["tip_width"], 1),
            "mass": round(1000 * d["mass"]), "support": support}  # fmt: skip


def bins(tools, name):
    if name == "support":
        return [(s, [i for i, t in enumerate(tools) if t["support"] == s]) for s in SUPPORTS]
    unit, edges = PARAMETERS[name][1:]
    labels = [f"≤ {edges[0]} {unit}", *(f"{a}–{b} {unit}" for a, b in zip(edges, edges[1:])),
              f"> {edges[-1]} {unit}"]  # fmt: skip
    cell = np.searchsorted(edges, [t[name] for t in tools], side="left")
    return [(label, np.flatnonzero(cell == k).tolist()) for k, label in enumerate(labels)]


def difference(a, b, rng, samples=4000):
    draws = np.empty(samples)
    n, s = a.shape
    for k in range(samples):
        row = rng.integers(0, n, n)
        draws[k] = a[row][:, rng.integers(0, s, s)].mean() - b[row][:, rng.integers(0, s, s)].mean()
    return [round(float(v), 1) for v in (a.mean() - b.mean(), *np.percentile(draws, [2.5, 97.5]))]


def main():
    success = {}
    with open(sys.argv[1], newline="") as f:
        for r in csv.DictReader(f):
            success[r["policy"], int(r["tool"]), int(r["seed"])] = 100 * float(r["success"])
    tools = [{"seed": t, **shape(t)} for t in ANALYSIS_TOOLS]
    y = {p: np.array([[success[name, t, s] for s in (1, 2, 3)] for t in ANALYSIS_TOOLS])
         for p, name in POLICIES.items()}  # fmt: skip
    for i, t in enumerate(tools):
        t.update({p: round(float(v[i].mean()), 1) for p, v in y.items()})
    novel = json.loads((HERE / "novel_results.json").read_text())["per_tool"]
    novel_tools = [shape(int(t)) for t in novel]
    best = 100 * np.array([t["v10 best"] for t in novel.values()])

    rng = np.random.default_rng(0)
    ranges = {}
    for name in ("support", *PARAMETERS):
        rows = []
        for label, i in bins(tools, name):
            row = {"label": label, "n": len(i)}
            row.update({p: round(float(v[i].mean()), 1) for p, v in y.items()})
            for a, b in (("px", "mp"), ("px", "me"), ("mp", "me")):
                row[f"{a}-{b}"] = difference(y[a][i], y[b][i], rng)
            rows.append(row)
        if name != "support":  # the v12 tools have other supports
            for row, (_, i) in zip(rows, bins(novel_tools, name)):
                row["v10"] = [len(i), round(float(best[i].mean()), 1) if i else None]
        ranges[name] = rows
    out = {"tools": tools, "ranges": ranges}
    (HERE / "tools200.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf8")
    for name, rows in ranges.items():
        print(name)
        for r in rows:
            print("  ", ascii(r))


if __name__ == "__main__":
    main()
