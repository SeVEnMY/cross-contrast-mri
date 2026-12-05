import numpy as np, sys
z = np.load(sys.argv[1]); n = "clean"
t = z[f"{n}|target"].astype(int); k = z[f"{n}|k"].astype(int)
pick = np.round(z[f"{n}|mi_pick"]).astype(int); subj = z[f"{n}|subj"]
pb = z[f"{n}|psnr_blind"]
anc = np.array([[c for c in range(3) if c != tt][1 - kk] for tt, kk in zip(t, k)])
us = np.unique(subj); D, P = [], {0: [], 1: [], 2: []}
for s in us:
    m1 = (subj == s) & (anc == 0)
    m2 = (subj == s) & (anc != 0) & (3 - t - anc == 0)
    D.append(0.5 * (pick[m1].mean() - pick[m2].mean()))
    for tt in range(3):
        P[tt].append(pb[(subj == s) & (t == tt)].mean())
D = np.abs(np.array(D))
def rk(a): return np.argsort(np.argsort(a))
for tt, lab in ((0, "T1"), (1, "T2"), (2, "PD")):
    p = np.array(P[tt]); r = np.corrcoef(rk(D), rk(p))[0, 1]
    hi, lo = p[D > 0.5].mean(), p[D <= 0.5].mean()
    print(f"target {lab}: spearman(|T1 offset est|, subject PSNR) {r:+.2f}; PSNR |off|>0.5: {hi:.2f} (n {np.sum(D > 0.5)}) vs <=0.5: {lo:.2f}")
