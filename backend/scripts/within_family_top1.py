"""Within-family top-1: given a family is present, does the argmax over its scoreable subtype
leaves pick a correct one? Product-facing view of the subtype metric (relative descent rule)."""
import json, sys
from pathlib import Path
import numpy as np
from disstruments.ml.eval.adopt import _arrays
from disstruments.ml.taxonomy import get_taxonomy
tax = get_taxonomy(); tidx = tax.index()
R = Path.home() / "datasets/disstruments-synth/eval_runs"
T = Path.home() / "datasets/disstruments-synth/preds/anchor/close/tables"
def run(name): return _arrays(sorted(R.glob(f"*_{name}"))[-1])
for ds, tbl in (("mo", "moises_leaf"), ("go", "golden_leaf")):
    leaves = json.load(open(T / f"{tbl}.json"))["nodes"]
    fams = {}
    for n in leaves: fams.setdefault(n.split(".")[0], []).append(n)
    print(f"\n=== {ds}: families", {f: len(l) for f, l in fams.items() if len(l) > 1})
    for arm in ("v7sg_s0", "CL1_s0", "CL2_s2"):
        a = run(f"cls_{ds}_{arm}"); col = {n: a.nodes.index(n) for n in leaves}
        out = []
        for f, ls in fams.items():
            if len(ls) < 2: continue
            ci = [tidx[n] for n in ls]; sc = [col[n] for n in ls]
            y, m = a.y_full[:, ci], a.m_full[:, ci]
            rows = np.where(m.all(1) & y.any(1) & a.y_full[:, tidx[f]])[0]   # family present, all subtypes observed, >=1 positive
            if len(rows) < 5: continue
            pred = a.scores[rows][:, sc].argmax(1)
            acc = y[rows, pred].mean()
            maj = y[rows].mean(0).max()                                       # always-guess-the-commonest-subtype baseline
            out.append(f"{f}: top-1 {acc:.2f} (n={len(rows)}, commonest-subtype baseline {maj:.2f})")
        print(f"{arm:8s} " + " | ".join(out))
