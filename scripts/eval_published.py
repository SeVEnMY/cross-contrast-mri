"""Blind 2D networks (AGI-Net, NAFNet-32) in the 15 conditions, alone and behind the matcher.

Items, corruptions and metric are those of the hybrid evaluation (the centre slices of
ContextEvalDataset are the 2D inputs). "+ LSM": the other source's centre slice is replaced
by the slice that the matcher picked for it given the anchor (stored picks of seed 0, ties
to offset 0; lsm_<split>.npz), and the same blind network reads the pair: no retraining. As in
the paper, misalignment uses the right anchor and the other conditions average both anchors.

Readings fixed before the run (test). AGI-Net aligns its kernels within the slice, so the
paper's claim predicts: (a) it loses at least 2 dB against its own clean PSNR at 1, 2 and 3
slices, as the blind NAFNet-32 does (3.3-6.9 dB); (b) with the matcher in front it comes
within 0.3 dB of its clean PSNR at 1, 2 and 3 slices. Whatever comes out is reported.

    python scripts/eval_published.py --split test \\
        --nets aginet_task2b_blind_seed0 nafnet32_task2b_blind_seed0 --out runs/published_test
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from context import ContextEvalDataset                 # noqa: E402
from data import _SliceStore, read_split               # noqa: E402
from eval_anchor import boot_ci, load                  # noqa: E402
from eval_lsm import conditions                        # noqa: E402
from eval_uncertainty_full import mmean                # noqa: E402
from train_task2 import autocast                       # noqa: E402

W, TIE = 3, 1e-6
SIDES = ("good", "bad")


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--nets", nargs="+", required=True)
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--runs", default=str(ROOT / "runs"))
    p.add_argument("--slices-dir", default="data/slices")
    p.add_argument("--batch-size", type=int, default=48)
    p.add_argument("--num-workers", type=int, default=10)
    p.add_argument("--device", default="cuda")
    p.add_argument("--conditions", default=None)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    dev, runs, t0 = a.device, Path(a.runs), time.time()
    torch.backends.cudnn.benchmark = True
    nets = {n: load(n, dev) for n in a.nets}
    assert all(m.mode == "blind" for m in nets.values())
    L = np.load(runs / f"lsm_{a.split}.npz")
    H = np.load(runs / f"ctx_{a.split}_hyb.npz")
    store = _SliceStore(ROOT / a.slices_dir, read_split(ROOT / f"splits/{a.split}.txt"))
    keep = set(a.conditions.split(",")) if a.conditions else None
    res, npz = {}, {}
    for name, cond in conditions():
        if keep and name not in keep:
            continue
        tc, key, mis = time.time(), name.replace("/", "_") + "|", name.startswith("misalign")
        ds = ContextEvalDataset(store=store, condition=cond, context=W, return_shift=True,
                                seed_context=3)
        n = len(ds.items)
        assert (L[key + "pos"] == np.arange(n)).all()
        off = {}
        for t in SIDES:
            o = L[key + "off_" + t].astype(np.int64)
            tie = L[key + "pmax_" + t].astype(float) - L[key + "pcen_" + t].astype(float) <= TIE
            off[t] = np.where((o != 0) & tie, 0, o)
        sides = SIDES[:1] if mis else SIDES         # misalignment is reported with the right anchor only
        out = {(m, v): [] for m in nets for v in ("alone",) + sides}
        at = 0
        for x, y, target, mask, r, k, shift in DataLoader(ds, a.batch_size, num_workers=a.num_workers):
            b = len(k)
            pos = np.arange(at, at + b)
            at += b
            assert np.allclose(H[key + "k"][pos], k.numpy()) and \
                np.allclose(H[key + "shift"][pos], shift.numpy(), atol=1e-4), name
            x, y = x.to(dev), y.to(dev)[:, 0]
            target, k = target.to(dev).long(), k.to(dev).long()
            mf = (mask.to(dev)[:, 0].float() > 0.5).float()
            ar, nw = torch.arange(b, device=dev), 2 * W + 1
            x2 = x[:, [W, nw + W]]
            psnr = lambda q, s: 10 * torch.log10(64.0 / mmean((q - y[s]) ** 2, mf[s]).clamp(min=1e-12))  # noqa: E731
            for m, net in nets.items():
                with autocast(dev):
                    q = net(x2, target)[0].float()[:, 0]
                base = psnr(q, ar)
                out[m, "alone"].append(base.cpu())
                for t, oth in (("good", k), ("bad", 1 - k))[:len(sides)]:
                    o = torch.from_numpy(off[t][pos]).to(dev)
                    v = base.clone()
                    s = torch.nonzero(o != 0)[:, 0]
                    if len(s):
                        xs = x2[s].clone()
                        xs[torch.arange(len(s), device=dev), oth[s]] = x[s, oth[s] * nw + W + o[s]]
                        with autocast(dev):
                            v[s] = psnr(net(xs, target[s])[0].float()[:, 0], s)
                    out[m, t].append(v.cpu())
        subj = H[key + "subj"]
        z = {q: torch.cat(v).numpy().astype(np.float64) for q, v in out.items()}
        res[name] = {"n": n}
        for m in nets:
            lsm = z[m, "good"] if mis else 0.5 * (z[m, "good"] + z[m, "bad"])
            res[name][m] = {"alone": float(z[m, "alone"].mean()), "lsm": float(lsm.mean()),
                            "lsm-alone": boot_ci(lsm - z[m, "alone"], subj)}
            npz.update({f"{key}{m}|{v}": z[m, v].astype(np.float32) for v in ("alone",) + sides})
        res[name]["check_nafnet_blind"] = float(np.abs(
            z["nafnet32_task2b_blind_seed0", "alone"] - H[key + "psnr_blind"]).max()) \
            if "nafnet32_task2b_blind_seed0" in nets else None
        Path(a.out + ".json").write_text(json.dumps(res, indent=1))
        np.savez_compressed(a.out + ".npz", **npz)
        print(f"  {name:13s} " + "  ".join(
            "%s %.3f +LSM %.3f (%+.3f [%+.3f,%+.3f])" % (
                m.split("_")[0], res[name][m]["alone"], res[name][m]["lsm"], *res[name][m]["lsm-alone"])
            for m in nets) + f"  check {res[name]['check_nafnet_blind']}  [{time.time() - tc:.0f}s]", flush=True)
    if len(res) == 15:
        for m in nets:
            c = res["clean"][m]["alone"]
            M = ("misalign1", "misalign2", "misalign3")
            print(f"{m}: mean(15) alone {np.mean([res[q][m]['alone'] for q in res]):.3f} "
                  f"+LSM {np.mean([res[q][m]['lsm'] for q in res]):.3f}; loss at 1/2/3 slices alone "
                  + " ".join(f"{c - res[q][m]['alone']:.2f}" for q in M) + ", +LSM "
                  + " ".join(f"{c - res[q][m]['lsm']:.3f}" for q in M))
    print("PUBLISHED_EVAL_OK")


if __name__ == "__main__":
    main()
