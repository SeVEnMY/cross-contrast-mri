"""Scores of the learned slice matcher for the item shown in the paper's figures (CPU).

The per-item results of eval_lsm.py keep only the pick, its probability and that of offset
0; the method figure shows all seven. Item and shift come from examples.json.

    python lsm_example.py --ckpt last.pt --tar slices_v2.tar --example examples.json \
        --out lsm_example.json
"""
import argparse
import io
import json
import sys
import tarfile
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from slice_match import load_matcher, pair_id, pick_offset  # noqa: E402

CON = ["t1", "t2", "pd"]


def main():
    p = argparse.ArgumentParser()
    for a in ("ckpt", "tar", "example", "out"):
        p.add_argument("--" + a, required=True)
    a = p.parse_args()
    torch.set_num_threads(2)
    M = json.loads(Path(a.example).read_text())
    with tarfile.open(a.tar) as t:
        m = [x for x in t if x.name.endswith("/" + M["subject"] + ".npz")][0]
        d = np.load(io.BytesIO(t.extractfile(m).read()))
        st = {c: d[c].astype(np.float32) for c in CON}
    net = load_matcher(a.ckpt, "cpu")
    i, n = M["slice"], M["n_slices"]
    assert st["t1"].shape[0] == n
    t = CON.index(M["target"])
    src = [c for c in range(3) if c != t]
    anc = src.index(CON.index(M["anchor"]))
    out = {"params": int(sum(q.numel() for q in net.parameters()))}
    ref = torch.from_numpy(st[M["anchor"]][i])[None]
    for name, shift in (("misalign2", int(M["conditions"]["misalign2"]["shift"])),
                        ("clean", 0)):
        js = np.clip(np.arange(i + shift - 3, i + shift + 4), 0, n - 1)
        cands = torch.from_numpy(st[M["affected"]][js])[None]
        with torch.no_grad():
            t0 = time.time()
            s = net(ref, cands, pair_id(torch.tensor([t]), torch.tensor([anc])))
            dt = time.time() - t0
        pr = s.softmax(1)
        out[name] = {"shift": shift, "scores": s[0].tolist(), "prob": pr[0].tolist(),
                     "pick": int(pick_offset(pr)[0]), "seconds": dt}
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out))
    print("LSM_EXAMPLE_OK")


if __name__ == "__main__":
    main()
