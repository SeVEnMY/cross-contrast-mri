"""Test evaluation of slice matchers trained with other seeds, reusing stored results.

The items, corruptions, windows and the rule (offset 0 at exact ties) are those of
scripts/eval_lsm.py --tiebreak. What differs is the cost: a25 is run only where its output
is not stored yet. For one item and anchor, a25's input depends on the picked offset alone,
so its PSNR is known
  * for offset 0: the stored a25 result (psnr_a25_*);
  * for the offset picked by mutual information: the stored hybrid (psnr_a25h_*);
  * for the offset picked by the seed-0 matcher (a25 seed 0 only): lsm_<split>.npz;
  * for the right offset of a source displaced by 1-3 whole slices, right anchor: the
    window then equals the clean window (positions are clamped one by one), so it is the
    stored a25 result of the clean condition.
Every other pick is run through a25. Per condition the first batch is also run in full and
compared with the stored values, which checks the lookup and the two checkpoints.

Matchers and a25 networks are crossed: --lsm lists the checkpoints, --a25 the pairs
RUN:TAG:SEED0 (TAG: suffix of ctx_<split><TAG>.npz; SEED0: 1 where lsm_<split>.npz belongs to
that network). For an a25 with SEED0 = 0 the wrong-anchor PSNR of misaligned items is left
NaN: the paper reports it for seed 0 only.

    python scripts/eval_lsm_seeds.py --split test \\
        --lsm runs/lsm_seed0/last.pt runs/lsm_seed1/last.pt runs/lsm_seed2/last.pt \\
        --a25 nafnet32_ctx3_anchor_seed0:_hyb:1 nafnet32_ctx3_anchor_seed1:_hyb_s1:0

Writes runs/lsmseeds_<split>_l<i>_a<j>.npz in the format of lsm_<split>.npz.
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

from context import ContextEvalDataset                          # noqa: E402
from data import _SliceStore, metric_mask, read_split           # noqa: E402
from eval_anchor import load                                    # noqa: E402
from eval_ctx import hybrid_input                               # noqa: E402
from eval_lsm import MIN_MASK, SEED_W, W, conditions            # noqa: E402
from eval_uncertainty_full import mmean                         # noqa: E402
from slice_match import WM, load_matcher, pair_id, pick_offset  # noqa: E402
from train_task2 import autocast                                # noqa: E402

SIDES = ("good", "bad")


def run_a25(net, x, y, target, mf, anc, off, dev, bs):
    """PSNR of the anchor network with the other source's window re-centred on off."""
    out = []
    for s in range(0, len(off), bs):
        q = slice(s, s + bs)
        xh = hybrid_input(x[q], W, 2 * W + 1, anc[q], off[q], WM)
        code = torch.zeros(len(xh), 2, device=dev)
        code[torch.arange(len(xh), device=dev), anc[q]] = 1.0
        with autocast(dev):
            p = net(xh, target[q], code)[0].float()[:, 0]
        out.append(10 * torch.log10(64.0 / mmean((p - y[q]) ** 2, mf[q]).clamp(min=1e-12)))
    return torch.cat(out)


def stored(H, M, L, key, mis, whole):
    """Per side: list of (offsets, psnr) already known for every stored item."""
    Wmi = int(M["Wmi"])
    k = key + "|"
    shift = H[k + "shift"].astype(np.float64)
    out = {}
    for t in SIDES:
        a = H[k + "psnr_a25_" + t].astype(np.float32)
        known = [(np.zeros(len(a)), a),
                 (M[k + "nmi_" + t].argmax(1) - Wmi, H[k + "psnr_a25h_" + t].astype(np.float32))]
        if L is not None:
            assert (L[k + "pos"] == np.arange(len(a))).all(), key
            known.append((L[k + "off_" + t], L[k + "psnr_lsm_" + t].astype(np.float32)))
        if mis and whole and t == "good":
            known.append((-shift, H["clean|psnr_a25_good"].astype(np.float32)))
        out[t] = [(o.astype(np.float32), v) for o, v in known]
    return out


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lsm", nargs="+", required=True)
    p.add_argument("--a25", nargs="+", required=True, help="RUN:TAG:SEED0")
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--runs", default=str(ROOT / "runs"))
    p.add_argument("--slices-dir", default="data/slices")
    p.add_argument("--conditions", default=None)
    p.add_argument("--batch-size", type=int, default=48)
    p.add_argument("--num-workers", type=int, default=10)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default=None, help="prefix; default runs/lsmseeds_<split>")
    a = p.parse_args()
    dev, runs, t0 = a.device, Path(a.runs), time.time()
    torch.backends.cudnn.benchmark = True
    lsms = [load_matcher(x, dev) for x in a.lsm]
    nets = []
    M = np.load(runs / f"mi_margin_{a.split}.npz")
    for spec in a.a25:
        run, tag, s0 = spec.split(":")
        net = load(run, dev)
        assert net.mode == "anchor", net.mode
        nets.append({"net": net, "H": np.load(runs / f"ctx_{a.split}{tag}.npz"), "s0": s0 == "1",
                     "L": np.load(runs / f"lsm_{a.split}.npz") if s0 == "1" else None})
    subjects = read_split(ROOT / f"splits/{a.split}.txt")
    store = _SliceStore(ROOT / a.slices_dir, subjects)
    probe = ContextEvalDataset(store=store, condition="clean", context=W, return_shift=True,
                               seed_context=SEED_W)
    valid = np.array([(np.asarray(metric_mask(store.slice_contrasts(i), t, probe.mask_protocol))
                       > 0.5).sum() >= MIN_MASK for i, t in probe.items])
    assert valid.all(), "the lookup assumes that every item is valid"
    print(f"{a.split}: {len(subjects)} subjects, {len(probe.items)} items; {len(lsms)} matchers x "
          f"{len(nets)} a25; setup {time.time() - t0:.0f}s", flush=True)
    keep = set(a.conditions.split(",")) if a.conditions else None
    conds = [c for c in conditions() if keep is None or c[0] in keep]
    res = {(i, j): {} for i in range(len(lsms)) for j in range(len(nets))}
    summ = {"split": a.split, "lsm": a.lsm, "a25": a.a25, "conditions": {}}
    prefix = a.out or str(runs / f"lsmseeds_{a.split}")
    for name, cond in conds:
        tc = time.time()
        key = name.replace("/", "_")
        mis = name.startswith("misalign")
        whole = mis and "_f" not in name
        ds = ContextEvalDataset(store=store, condition=cond, context=W, return_shift=True,
                                seed_context=SEED_W)
        assert ds.items == probe.items
        for q in nets:
            q["known"] = stored(q["H"], M, q["L"], key, mis, whole)
        dl = DataLoader(ds, batch_size=a.batch_size, shuffle=False, num_workers=a.num_workers)
        cols = {r: {} for r in res}
        st = {"n_a25": [0] * len(nets), "check_maxdiff": [0.0] * len(nets),
              "check_meandiff": [0.0] * len(nets)}
        at = 0
        for ib, (x, y, target, mask, r, k, shift) in enumerate(dl):
            n = len(k)
            ar = torch.arange(n, device=dev)
            pos = np.arange(at, at + n)
            at += n
            x, y = x.to(dev), y.to(dev)[:, 0]
            target, k = target.to(dev).long(), k.to(dev).long()
            mf = (mask.to(dev)[:, 0].float() > 0.5).float()
            for q in nets:
                h = q["H"]
                for nm, v in (("k", k), ("shift", shift), ("target", target)):
                    assert np.allclose(h[f"{key}|{nm}"][pos].astype(float),
                                       v.cpu().numpy().astype(float), atol=1e-4), (name, nm)
            xs = x.float()
            for t, anc in zip(SIDES, (1 - k, k)):
                other = 1 - anc
                n_w = 2 * W + 1
                ref = xs[ar, anc * n_w + W]
                cands = torch.stack([xs[ar, other * n_w + W + d] for d in range(-WM, WM + 1)], 1)
                offs = []
                for i, lsm in enumerate(lsms):
                    with autocast(dev):
                        s = lsm(ref, cands, pair_id(target, anc)).float()
                    prob = s.softmax(1)
                    off = pick_offset(prob, True)
                    offs.append(off)
                    for j in range(len(nets)):
                        c = cols[i, j]
                        c.setdefault("off_" + t, []).append(off.float().cpu())
                        c.setdefault("pmax_" + t, []).append(prob.max(1).values.cpu())
                        c.setdefault("pcen_" + t, []).append(prob[:, WM].cpu())
                for j, q in enumerate(nets):
                    if mis and t == "bad" and not q["s0"]:
                        for i in range(len(lsms)):
                            cols[i, j].setdefault("psnr_lsm_" + t, []).append(
                                torch.full((n,), float("nan")))
                        continue
                    val = torch.full((n, 2 * WM + 1), float("nan"))
                    for o, v in reversed(q["known"][t]):      # offset 0 written last, it wins
                        o_ = torch.from_numpy(o[pos])
                        ok = (o_.round() == o_) & (o_.abs() <= WM)
                        rows = torch.nonzero(ok)[:, 0]
                        val[rows, (o_[rows] + WM).long()] = torch.from_numpy(v[pos])[rows]
                    if ib == 0:                               # check lookups against the network
                        rows, col = torch.nonzero(~val.isnan(), as_tuple=True)
                        rd, od = rows.to(dev), (col - WM).to(dev)
                        got = run_a25(q["net"], x[rd], y[rd], target[rd], mf[rd], anc[rd], od, dev,
                                      a.batch_size).cpu()
                        d = got - val[rows, col]
                        st["check_maxdiff"][j] = max(st["check_maxdiff"][j], float(d.abs().max()))
                        st["check_meandiff"][j] = max(st["check_meandiff"][j], abs(float(d.mean())))
                    want = torch.zeros(n, 2 * WM + 1, dtype=torch.bool)
                    for off in offs:
                        want[torch.arange(n), (off + WM).cpu()] = True
                    rows, col = torch.nonzero(want & val.isnan(), as_tuple=True)
                    if len(rows):
                        rd, od = rows.to(dev), (col - WM).to(dev)
                        val[rows, col] = run_a25(q["net"], x[rd], y[rd], target[rd], mf[rd], anc[rd],
                                                 od, dev, a.batch_size).cpu()
                        st["n_a25"][j] += len(rows)
                    for i, off in enumerate(offs):
                        cols[i, j].setdefault("psnr_lsm_" + t, []).append(
                            val[torch.arange(n), (off + WM).cpu()])
            for c in cols.values():
                c.setdefault("shift", []).append(shift.float())
                c.setdefault("k", []).append(k.float().cpu())
                c.setdefault("target", []).append(target.float().cpu())
        out = {"n": at, **st}
        for r, c in cols.items():
            o = {b: torch.cat(v).numpy().astype(np.float32) for b, v in c.items()}
            for b, v in o.items():
                res[r][f"{key}|{b}"] = v
            res[r][f"{key}|pos"] = np.arange(at)
            g, b = o["psnr_lsm_good"], o["psnr_lsm_bad"]
            out["l%d_a%d" % r] = {
                "psnr": float((g if mis else 0.5 * (g + b)).mean()),
                "acc": float((np.abs(o["off_good"] + o["shift"]) <= 0.5).mean())}
            np.savez_compressed(f"{prefix}_l{r[0]}_a{r[1]}.npz", **res[r])
        summ["conditions"][name] = out
        Path(prefix + ".json").write_text(json.dumps(summ, indent=1))
        print(f"  {name:13s} n {at} a25 runs {st['n_a25']} check max "
              f"{max(st['check_maxdiff']):.3f} mean {max(st['check_meandiff']):.4f}  "
              + "  ".join("%s %.3f/%.3f" % (r_, v["psnr"], v["acc"]) for r_, v in out.items()
                          if r_.startswith("l"))
              + f"  [{time.time() - tc:.0f}s, total {time.time() - t0:.0f}s]", flush=True)
    print("LSM_SEEDS_EVAL_OK", flush=True)


if __name__ == "__main__":
    main()
