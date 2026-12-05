import numpy as np, sys
z = np.load(sys.argv[1])
CON = ("t1", "t2", "pd")
for n in ("clean", "misalign3"):
    t = z[f"{n}|target"].astype(int); k = z[f"{n}|k"].astype(int)
    hit = z[f"{n}|mi_hit"]; d = z[f"{n}|psnr_mi_good"] - z[f"{n}|psnr_blind"]
    pick = z[f"{n}|mi_pick"] + z[f"{n}|shift"]
    print(n)
    for tt in range(3):
        for kk in range(2):
            src = [c for c in range(3) if c != tt]
            m = (t == tt) & (k == kk)
            miss = m & (hit == 0)
            print(f"  target {CON[tt]} anchor {CON[src[1-kk]]} other {CON[src[kk]]}:"
                  f" hit {hit[m].mean():.2f}  dPSNR(mi-blind) hit {d[m & (hit == 1)].mean():+.2f}"
                  f" miss {d[miss].mean():+.2f}  miss |off|=1 {d[miss & (np.abs(pick) == 1)].mean():+.2f}")
