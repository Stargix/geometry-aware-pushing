"""Which tool properties favour memory, the told shape, or both? (protocol v6)

From the per-checkpoint CSV of ``analyze_traces.py --out`` (here: the three
256-tool policies on the 200 analysis tools), per-tool success is averaged over
training seeds and set against the tool's shape descriptors
(``descriptors.tool_descriptors``), for each policy and for each pairwise
difference (``protocol.SCALING_RANKING_PAIRS``; e.g. pointnet64_xyz - memory: where
being told the shape beats inferring it):

1. Spearman rank correlation of each descriptor with success, with a permutation
   p-value (one descriptor at a time);
2. a multiple linear regression on standardized descriptors (points of success
   per standard deviation, other descriptors held fixed), with 95 % bootstrap
   intervals over tools. Lever arm and tip offset are strongly correlated, so their
   separate coefficients are uncertain; read them together;
3. a regression tree of depth ``--depth`` (leaves of at least ``--min-leaf``
   tools): the few thresholds that best split the tools by success, as rules;
4. k-means clusters of the standardized descriptors: groups of similar tools,
   with each group's success per policy;
5. success per head type.

Many tables over one set of tools: descriptive, read the strong effects.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

NUMERIC = ("length", "lever_arm", "tip_offset", "tip_width", "mass", "parts", "bends")
UNITS = {"length": 100, "lever_arm": 100, "tip_offset": 100, "tip_width": 100, "mass": 1000}
POLICY_ORDER = ("memory_pointnet", "pointnet64_xyz", "memory")


def standardize(x: np.ndarray) -> np.ndarray:
    std = x.std(axis=0)
    std[std < 1e-12] = 1.0
    return (x - x.mean(axis=0)) / std


def regression(x: np.ndarray, y: np.ndarray, samples: int = 1000, seed: int = 0) -> dict:
    """Least-squares coefficients on standardized x, with bootstrap 95 % intervals."""
    z = np.column_stack((np.ones(len(x)), standardize(x)))
    coef = np.linalg.lstsq(z, y, rcond=None)[0][1:]
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(samples):
        pick = rng.integers(0, len(y), len(y))
        zb = np.column_stack((np.ones(len(pick)), standardize(x[pick])))
        boot.append(np.linalg.lstsq(zb, y[pick], rcond=None)[0][1:])
    low, high = np.percentile(np.array(boot), [2.5, 97.5], axis=0)
    fitted = z @ np.linalg.lstsq(z, y, rcond=None)[0]
    r2 = 1.0 - ((y - fitted) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-12)
    return {"coef": coef.tolist(), "low": low.tolist(), "high": high.tolist(), "r2": float(r2)}


def grow_tree(x: np.ndarray, y: np.ndarray, depth: int, min_leaf: int) -> dict:
    """A regression tree (squared error) as nested dicts."""
    node = {"n": int(len(y)), "mean": float(y.mean())}
    if depth == 0 or len(y) < 2 * min_leaf:
        return node
    best = None
    base = ((y - y.mean()) ** 2).sum()
    for j in range(x.shape[1]):
        order = np.argsort(x[:, j], kind="stable")
        xs, ys = x[order, j], y[order]
        cumsum, cumsq = np.cumsum(ys), np.cumsum(ys**2)
        total, total_sq = cumsum[-1], cumsq[-1]
        for i in range(min_leaf, len(ys) - min_leaf + 1):
            if xs[i - 1] == xs[i]:
                continue
            left_n, right_n = i, len(ys) - i
            left = cumsq[i - 1] - cumsum[i - 1] ** 2 / left_n
            right = (total_sq - cumsq[i - 1]) - (total - cumsum[i - 1]) ** 2 / right_n
            gain = base - left - right
            if best is None or gain > best[0] + 1e-12:
                best = (gain, j, 0.5 * (xs[i - 1] + xs[i]))
    if best is None or best[0] <= 1e-12:
        return node
    _, j, threshold = best
    below = x[:, j] <= threshold
    node |= {
        "feature": j,
        "threshold": float(threshold),
        "left": grow_tree(x[below], y[below], depth - 1, min_leaf),
        "right": grow_tree(x[~below], y[~below], depth - 1, min_leaf),
    }
    return node


def tree_rules(node: dict, names, prefix: str = "") -> list[str]:
    """Leaves as readable rules: 'tip_offset > 6.1 cm, length <= 18.0 cm: 41 tools, +23.1'."""
    if "feature" not in node:
        return [f"{prefix or 'all tools'}: {node['n']} tools, {node['mean'] * 100:+.1f}"]
    name = names[node["feature"]]
    scale = UNITS.get(name, 1)
    unit = {100: " cm", 1000: " g"}.get(scale, "")
    value = f"{node['threshold'] * scale:.1f}{unit}"
    join = ", " if prefix else ""
    return tree_rules(node["left"], names, f"{prefix}{join}{name} <= {value}") + tree_rules(
        node["right"], names, f"{prefix}{join}{name} > {value}"
    )


def kmeans(x: np.ndarray, k: int, restarts: int = 20, iterations: int = 100, seed: int = 0):
    """Labels and centres of the best of ``restarts`` k-means runs (k-means++ starts)."""
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(restarts):
        centres = [x[rng.integers(len(x))]]
        for _ in range(1, k):
            d2 = np.min([((x - c) ** 2).sum(axis=1) for c in centres], axis=0)
            centres.append(x[rng.choice(len(x), p=d2 / d2.sum())])
        centres = np.array(centres)
        for _ in range(iterations):
            labels = ((x[:, None, :] - centres[None]) ** 2).sum(axis=2).argmin(axis=1)
            new = np.array([x[labels == c].mean(axis=0) if (labels == c).any() else centres[c]
                            for c in range(k)])  # fmt: skip
            if np.allclose(new, centres):
                break
            centres = new
        inertia = ((x - centres[labels]) ** 2).sum()
        if best is None or inertia < best[0]:
            best = (inertia, labels, centres)
    return best[1], best[2]


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("csv", type=Path, help="Per-checkpoint CSV from analyze_traces.py --out")
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--min-leaf", type=int, default=20)
    parser.add_argument("--clusters", type=int, default=4)
    parser.add_argument("--permutations", type=int, default=2000)
    parser.add_argument("--out", type=Path, required=True, help="JSON with every table")
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"Refusing to overwrite: {args.out}")

    from analyze_tools import load_rows, per_tool, spearman

    from effector_geometry.descriptors import tool_descriptors
    from effector_geometry.protocol import SCALING_RANKING_PAIRS, protocol_tool

    table = per_tool(load_rows(args.csv))
    policies = [p for p in POLICY_ORDER if p in table] + sorted(set(table) - set(POLICY_ORDER))
    tools = sorted(set.intersection(*(set(table[p]) for p in policies)))
    if len(tools) < 2 * args.min_leaf:
        parser.error(f"{len(tools)} tools evaluated by every policy: too few")
    descriptors = {t: tool_descriptors(protocol_tool(t)) for t in tools}
    x = np.array([[descriptors[t][n] for n in NUMERIC] for t in tools], dtype=float)
    columns = {p: np.array([table[p][t]["success"] for t in tools]) for p in policies}
    for a, b in SCALING_RANKING_PAIRS:
        if a in columns and b in columns:
            columns[f"{a} - {b}"] = columns[a] - columns[b]
    report = {"tools": tools, "descriptors": descriptors, "policies": policies}
    print(
        f"{len(tools)} tools; success mean over seeds: "
        + ", ".join(f"{p} {columns[p].mean() * 100:.1f} %" for p in policies)
        + "\n"
    )

    print("== 1. Spearman rho with each descriptor [permutation p]")
    print(f"{'':<12s}" + "".join(f"{c:>34s}" for c in columns))
    report["spearman"] = {}
    for j, name in enumerate(NUMERIC):
        cells = []
        for column, y in columns.items():
            rho, p = spearman(x[:, j], y, args.permutations)
            report["spearman"].setdefault(column, {})[name] = {"rho": rho, "p": p}
            cells.append(f"{rho:+.2f} [p={p:.3f}]")
        print(f"{name:<12s}" + "".join(f"{c:>34s}" for c in cells))

    print("\n== 2. Multiple regression: points of success per sd of each descriptor [95 % CI]")
    print(f"{'':<12s}" + "".join(f"{c:>34s}" for c in columns))
    report["regression"] = {c: regression(x, y) for c, y in columns.items()}
    for j, name in enumerate(NUMERIC):
        cells = [f"{r['coef'][j] * 100:+.1f} [{r['low'][j] * 100:+.1f}, {r['high'][j] * 100:+.1f}]"
                 for r in report["regression"].values()]  # fmt: skip
        print(f"{name:<12s}" + "".join(f"{c:>34s}" for c in cells))
    print(f"{'R^2':<12s}" + "".join(f"{r['r2']:>34.2f}" for r in report["regression"].values()))

    print(
        f"\n== 3. Regression trees (depth {args.depth}, leaves >= {args.min_leaf} tools):"
        " mean success (points) per leaf"
    )
    report["trees"] = {}
    for column, y in columns.items():
        tree = grow_tree(x, y, args.depth, args.min_leaf)
        report["trees"][column] = tree
        print(f"-- {column}")
        for rule in tree_rules(tree, NUMERIC):
            print(f"   {rule}")

    labels, _ = kmeans(standardize(x), args.clusters)
    print(
        f"\n== 4. {args.clusters} clusters of similar tools (k-means on standardized descriptors)"
    )
    shown = ("length", "lever_arm", "tip_offset", "tip_width", "mass")
    print(
        f"{'cluster':<9s}{'tools':>6s}"
        + "".join(f"{n:>11s}" for n in shown)
        + "".join(f"{p:>17s}" for p in policies)
        + "   heads"
    )
    report["clusters"] = []
    for c in range(args.clusters):
        members = labels == c
        heads = {}
        for t, m in zip(tools, members):
            if m:
                heads[descriptors[t]["head"]] = heads.get(descriptors[t]["head"], 0) + 1
        top = ", ".join(f"{h} {n}" for h, n in sorted(heads.items(), key=lambda i: -i[1])[:3])
        means = {n: float(x[members, NUMERIC.index(n)].mean()) for n in NUMERIC}
        success = {p: float(columns[p][members].mean()) for p in policies}
        report["clusters"].append({"tools": [t for t, m in zip(tools, members) if m],
                                   "descriptor_means": means, "success": success,
                                   "heads": heads})  # fmt: skip
        print(
            f"{c:<9d}{int(members.sum()):>6d}"
            + "".join(f"{means[n] * UNITS.get(n, 1):>11.1f}" for n in shown)
            + "".join(f"{success[p] * 100:>16.1f}%" for p in policies)
            + f"   {top}"
        )
    print("   (lengths, lever arm, tip offset and width in cm, mass in g)")

    print("\n== 5. Success per head type, %")
    heads = sorted({descriptors[t]["head"] for t in tools})
    report["heads"] = {}
    print(f"{'head':<12s}{'tools':>6s}" + "".join(f"{p:>17s}" for p in policies))
    for head in heads:
        members = np.array([descriptors[t]["head"] == head for t in tools])
        success = {p: float(columns[p][members].mean()) for p in policies}
        report["heads"][head] = {"tools": int(members.sum()), "success": success}
        print(
            f"{head:<12s}{int(members.sum()):>6d}"
            + "".join(f"{success[p] * 100:>16.1f}%" for p in policies)
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nTables written to {args.out}")


if __name__ == "__main__":
    main()
