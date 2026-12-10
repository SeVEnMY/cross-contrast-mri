import numpy as np, sys
z = np.load(sys.argv[1]); n = "clean"
t = z[f"{n}|target"].astype(int); k = z[f"{n}|k"].astype(int)
pick = np.round(z[f"{n}|mi_pick"]).astype(int); subj = z[f"{n}|subj"]
anc = np.array([[c for c in range(3) if c != tt][1 - kk] for tt, kk in zip(t, k)])
oth = 3 - t - anc
for a_, o_, lab in ((0, None, "anchor T1 -> other PD/T2"), (None, 0, "anchor PD/T2 -> other T1"), (1, 2, "anchor T2 -> other PD")):
    m = (anc == a_) if a_ is not None else (oth == o_)
    if a_ == 1: m = (anc == 1) & (oth == 2)
    rows = []
    for s in np.unique(subj[m]):
        p = pick[m & (subj == s)]
        rows.append((p.mean(), (p == 0).mean(), (p == 1).mean(), (p == -1).mean(), len(p)))
    r = np.array(rows)
    cons = np.mean(np.maximum(r[:, 2], r[:, 3]) / np.maximum(1e-9, r[:, 2] + r[:, 3]))
    print(f"{lab}: subjects {len(r)}; per-subject mean pick: quartiles "
          + " ".join(f"{q:+.2f}" for q in np.percentile(r[:, 0], [0, 10, 25, 50, 75, 90, 100]))
          + f"; frac subjects |mean|>0.5: {np.mean(np.abs(r[:, 0]) > 0.5):.2f}; sign consistency of +-1 picks {cons:.2f}")
