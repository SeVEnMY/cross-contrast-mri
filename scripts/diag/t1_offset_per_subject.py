import numpy as np, sys
z = np.load(sys.argv[1]); n = "clean"
t = z[f"{n}|target"].astype(int); k = z[f"{n}|k"].astype(int)
pick = np.round(z[f"{n}|mi_pick"]).astype(int); subj = z[f"{n}|subj"].astype(int)
anc = np.array([[c for c in range(3) if c != tt][1 - kk] for tt, kk in zip(t, k)])
out = []
for s in np.unique(subj):
    m1 = (subj == s) & (anc == 0); m2 = (subj == s) & (anc != 0) & (3 - t - anc == 0)
    out.append(f"{s}:{0.5 * (pick[m1].mean() - pick[m2].mean()):+.2f}")
print(" ".join(out))
