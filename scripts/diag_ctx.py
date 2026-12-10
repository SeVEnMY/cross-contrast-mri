"""Summary of an eval_ctx.py run and a diagnosis of the MI slice-reselection
baseline (where it picks the wrong slice), plus a post-hoc gated-MI policy
(re-select only when the LOSO detector flags; tau from the validation fit).

    python scripts/diag_ctx.py runs/ctx_val_seed0.json
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval_anchor import boot_ci  # noqa: E402

CON = ("t1", "t2", "pd")
js = Path(sys.argv[1])
d = json.loads(js.read_text())
z = np.load(js.with_suffix(".npz"))
names = list(d["conditions"])
cols = ["blind", "oracle_true", "always_flag", "gate_flag", "mi_blind",
        "aft", "a2d", "b25", "a25"]
print("PSNR " + " ".join(f"{c[:7]:>7s}" for c in cols) + "  mi_acc")
for n in names:
    c = d["conditions"][n]
    print(f"{n[:12]:12s} " + " ".join(f"{c[k]:7.3f}" for k in cols)
          + f"  {c.get('mi_acc', float('nan')):.3f}")
keys = ["a25-blind", "a25-always_flag", "a25-oracle_true", "a25-mi_blind",
        "a25-b25", "a25-a2d", "a2d-aft", "a2d-always_flag", "b25-blind"]
print("\ndiff mean[lo,hi]")
for k in keys:
    row = []
    for n in names:
        v = d["conditions"][n]["diff"].get(k)
        if v is None and k == "b25-blind":
            pass
        row.append("   n/a          " if v is None else
                   "{:+.2f}[{:+.2f},{:+.2f}]".format(*v))
    print(f"{k:16s} " + " ".join(row))

tau = d["tau"]


def arr(n, k):
    return z[f"{n.replace('/', '_')}|{k}"]


print("\nMI diagnosis (good anchor; pick offset relative to the right slice)")
for n in ("clean", "misalign1", "misalign3", "misalign_f15"):
    if f"{n}|mi_hit" not in z:
        continue
    hit, pick, sh = arr(n, "mi_hit"), arr(n, "mi_pick"), arr(n, "shift")
    t, k, subj = arr(n, "target").astype(int), arr(n, "k").astype(int), \
        arr(n, "subj")
    rel = np.round(pick + sh).astype(int)
    vals, cnt = np.unique(rel, return_counts=True)
    print(f"  {n}: hit {hit.mean():.3f}; picked - right: "
          + " ".join(f"{v:+d}:{c / len(rel):.2f}" for v, c in zip(vals, cnt)))
    pair = {}
    for tt, kk, h in zip(t, k, hit):
        src = [c for c in range(3) if c != tt]
        key = f"anchor {CON[src[1 - kk]]} / other {CON[src[kk]]}"
        pair.setdefault(key, []).append(h)
    for key in sorted(pair):
        print(f"    {key:24s} hit {np.mean(pair[key]):.3f} (n {len(pair[key])})")
    us = np.unique(subj)
    per = np.array([hit[subj == s].mean() for s in us])
    print(f"    subjects: {len(us)}, hit<0.5 in {np.mean(per < 0.5):.2f}, "
          f"per-subject hit quartiles "
          + " ".join(f"{q:.2f}" for q in np.percentile(per, [0, 25, 50, 75, 100])))

print(f"\ngated MI (loso > tau={tau:.4f} ? MI re-selection : blind)")
for n in names:
    if f"{n.replace('/', '_')}|psnr_mi_good" not in z:
        continue
    b = arr(n, "psnr_blind")
    mg, mb = arr(n, "psnr_mi_good"), arr(n, "psnr_mi_bad")
    mis = n.startswith("misalign")
    mi = mg if mis else 0.5 * (mg + mb)
    flag = arr(n, "loso") > tau
    g = np.where(flag, mi, b)
    a25 = arr(n, "psnr_a25_good") if mis else \
        0.5 * (arr(n, "psnr_a25_good") + arr(n, "psnr_a25_bad"))
    m, lo, hi = boot_ci(g - b, arr(n, "subj"))
    m2, lo2, hi2 = boot_ci(a25 - g, arr(n, "subj"))
    print(f"  {n:13s} flag {flag.mean():.2f}  gatedMI {g.mean():.3f}  "
          f"-blind {m:+.2f}[{lo:+.2f},{hi:+.2f}]  a25-gatedMI "
          f"{m2:+.2f}[{lo2:+.2f},{hi2:+.2f}]")
