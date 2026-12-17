"""Validation of the learned slice matcher (slice_match.py) as the
re-selection step of the hybrid, against NMI re-selection (eval_ctx.py) and
the stricter gate (scripts/fit_reselect_gate.py).

Same items, same corruptions and the same windows as the hybrid evaluation
(ContextEvalDataset with W = 6 and seed_context = 3, i.e. eval_ctx.py
--hybrid a25): for each anchor (good: anchor = 1 - k; bad: anchor = k) the
matcher scores the other source's slices at offsets -3..3 against the
anchor's centre slice, the other source's window is re-centred on the pick
(eval_ctx.hybrid_input) and the frozen anchor net a25 reads it with the
anchor code. No gate: a pick of 0 leaves a25's input unchanged.

Per item, the stored hybrid run (runs/ctx_<split>_hyb.json / .npz) and the
MI margins (runs/mi_margin_<split>.npz) give a25, the ungated MI hybrid
(hyb) and the stricter gate's policy (primary: t, delta from
results/v2/hybrid_gate2.json), through fit_reselect_gate.load / policy.
Policies as in eval_ctx: misalignment conditions use the good anchor, the
others average the two anchors.

Checks: k, shift and target of every item equal the stored run's; where the
matcher picks 0, its PSNR is a25's; where its good-anchor pick equals the
stored MI pick, its PSNR is the hybrid's (max |difference| reported).

Criteria (fixed before the run): (a) matcher hit rate >= MI's in every
condition; (b) equal-weight mean PSNR over the 15 conditions above the
stricter gate's (31.582 on the full validation split); (c) no condition
more than 0.10 dB below a25.

    python scripts/eval_lsm.py --lsm runs/lsm_seed0/last.pt --split val

--tiebreak picks offset 0 at exact ties (slice_match.pick_offset); --a25 and
--lsm also take the fine-tuned pair of scripts/finetune_e2e.py
(--a25 <run> --lsm runs/<run>/lsm.pt).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from context import FRAC, ContextEvalDataset                    # noqa: E402
from data import MISALIGN, _SliceStore, metric_mask, read_split  # noqa: E402
from eval_anchor import boot_ci, load                           # noqa: E402
from eval_ctx import hybrid_input                               # noqa: E402
from eval_uncertainty_full import mmean                         # noqa: E402
from fit_reselect_gate import load as load_ref, policy          # noqa: E402
from slice_match import (WM, load_matcher, pair_id,              # noqa: E402
                         pick_offset)
from train_task2 import autocast                                # noqa: E402

W = 6            # dataset half-width of the hybrid evaluation (3 + WM)
SEED_W = 3       # its seed_context: central 7 slices as the W = 3 dataset
MIN_MASK = 100
SAFE_DB = 0.10


def conditions():
    c = [("clean", "clean")]
    c += [(f"misalign{l}", (MISALIGN, s))
          for l, s in (("1", 1 / 3), ("2", 2 / 3), ("3", 1.0))]
    c += [(f"{a}/sev", (a, 1.0)) for a in ("rician", "motion", "bias",
                                            "ghosting")]
    c += [(f"{a}/mod", (a, 2 / 3)) for a in ("rician", "motion", "bias",
                                              "ghosting")]
    c += [(f"misalign_f{int(o * 10):02d}", (FRAC, o)) for o in (0.5, 1.5,
                                                                 2.5)]
    return c


@torch.no_grad()
def run_condition(lsm, a25, ds, idx, dev, bs, nw, tiebreak=False):
    dl = DataLoader(Subset(ds, idx), batch_size=bs, shuffle=False,
                    num_workers=nw)
    n_w = 2 * W + 1
    cols = {}
    for x, y, target, mask, r, k, shift in dl:
        n = x.shape[0]
        ar = torch.arange(n, device=dev)
        x, y = x.to(dev), y.to(dev)[:, 0]
        target, k = target.to(dev).long(), k.to(dev).long()
        m = mask.to(dev)[:, 0].float() > 0.5
        mf = m.float()
        xs = x.float()
        vals = {}
        for tag, anc in (("good", 1 - k), ("bad", k)):
            other = 1 - anc
            ref = xs[ar, anc * n_w + W]
            cands = torch.stack([xs[ar, other * n_w + W + d]
                                 for d in range(-WM, WM + 1)], 1)
            with autocast(dev):
                s = lsm(ref, cands, pair_id(target, anc)).float()
            prob = s.softmax(1)
            off = pick_offset(prob, tiebreak)
            xh = hybrid_input(x, W, n_w, anc, off, WM)
            code = torch.zeros(n, 2, device=dev)
            code[ar, anc] = 1.0
            with autocast(dev):
                p = a25(xh, target, code)[0].float()[:, 0]
            vals[f"psnr_lsm_{tag}"] = 10 * torch.log10(
                64.0 / mmean((p - y) ** 2, mf).clamp(min=1e-12))
            vals[f"off_{tag}"] = off.float()
            vals[f"pmax_{tag}"] = prob.max(1).values
            vals[f"pcen_{tag}"] = prob[:, WM]
        vals["shift"] = shift.to(dev).float()
        vals["k"] = k.float()
        vals["target"] = target.float()
        valid = m.flatten(1).sum(1) >= MIN_MASK
        for a, v in vals.items():
            cols.setdefault(a, []).append(v[valid].float().cpu())
        cols.setdefault("_valid", []).append(valid.cpu())
    return {a: torch.cat(v).numpy() for a, v in cols.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lsm", required=True)
    p.add_argument("--a25", default="nafnet32_ctx3_anchor_seed0")
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--runs", default=str(ROOT / "runs"),
                   help="dir with ctx_<split>_hyb.json/.npz and "
                        "mi_margin_<split>.npz")
    p.add_argument("--gate-json", default=str(ROOT / "results/v2/"
                                               "hybrid_gate2.json"))
    p.add_argument("--slices-dir", default="data/slices")
    p.add_argument("--stride", type=int, default=1,
                   help="evaluate every stride-th item (paired with the "
                        "stored per-item results all the same)")
    p.add_argument("--subjects", type=int, default=None)
    p.add_argument("--conditions", default=None)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=10)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default=None)
    p.add_argument("--tiebreak", action="store_true",
                   help="offset 0 when p(0) is within 1e-6 of the maximum "
                        "(slice_match.pick_offset; EXPERIMENT_LOG 16c)")
    p.add_argument("--no-ref", action="store_true",
                   help="skip the stored-run comparison (smoke tests)")
    args = p.parse_args()
    dev = args.device
    torch.backends.cudnn.benchmark = True
    t0 = time.time()

    lsm = load_matcher(args.lsm, dev)
    a25 = load(args.a25, dev)
    assert a25.mode == "anchor", a25.mode
    subjects = read_split(ROOT / f"splits/{args.split}.txt")
    if args.subjects:
        subjects = subjects[:args.subjects]
    store = _SliceStore(ROOT / args.slices_dir, subjects)
    conds = conditions()
    if args.conditions:
        keep = set(args.conditions.split(","))
        conds = [c for c in conds if c[0] in keep]

    # validity is condition-independent (mask from the clean stack): map
    # every item to its position in the stored valid-only arrays
    probe = ContextEvalDataset(store=store, condition="clean", context=W,
                               return_shift=True, seed_context=SEED_W)
    valid_full = np.array([
        (np.asarray(metric_mask(store.slice_contrasts(i), t,
                                probe.mask_protocol)) > 0.5).sum()
        >= MIN_MASK for i, t in probe.items])
    pos_full = np.cumsum(valid_full) - 1
    idx = np.arange(0, len(probe.items), args.stride)
    subj_all = np.array([store.index[i][0] for i, _ in probe.items])
    print(f"lsm eval ({args.split}, {len(subjects)} subjects, "
          f"{len(probe.items)} items/condition, {int(valid_full.sum())} "
          f"valid, stride {args.stride} -> {len(idx)}), "
          f"setup {time.time()-t0:.0f}s", flush=True)

    ref = gate = None
    if not args.no_ref:
        ref, tau, _ = load_ref(args.split, Path(args.runs))
        H = np.load(Path(args.runs) / f"ctx_{args.split}_hyb.npz")
        gate = json.loads(Path(args.gate_json).read_text())[
            "selected"]["primary"]

    tag = args.out or str(ROOT / "runs" / f"lsm_{args.split}")
    out_json, out_npz = Path(tag + ".json"), Path(tag + ".npz")
    summ = {"split": args.split, "lsm": args.lsm, "a25": args.a25,
            "tiebreak": bool(args.tiebreak), "stride": args.stride, "n_subjects": len(subjects),
            "gate_primary": gate, "conditions": {}}
    npz = {}
    for name, cond in conds:
        tc = time.time()
        ds = ContextEvalDataset(store=store, condition=cond, context=W,
                                return_shift=True, seed_context=SEED_W)
        assert ds.items == probe.items
        o = run_condition(lsm, a25, ds, idx, dev, args.batch_size,
                          args.num_workers, args.tiebreak)
        vsub = o.pop("_valid")
        assert np.array_equal(vsub, valid_full[idx]), name
        pos = pos_full[idx][vsub]
        mis = name.startswith("misalign")
        lg, lb = o["psnr_lsm_good"], o["psnr_lsm_bad"]
        pol = {"lsm": lg if mis else 0.5 * (lg + lb)}
        res = {"n": int(len(lg)),
               "lsm_acc": float((np.abs(o["off_good"] + o["shift"]) <= 0.5)
                                .mean()),
               "lsm_pick0_good": float((o["off_good"] == 0).mean())}
        subj = subj_all[idx][vsub]
        if ref is not None:
            key = name.replace("/", "_")
            c = ref[name]
            for a in ("k", "shift", "target"):
                assert np.allclose(H[f"{key}|{a}"][pos].astype(float),
                                   o[a].astype(float), atol=1e-4), (name, a)
            assert np.array_equal(c["subj"][pos], subj), name
            mi_pick = H[f"{key}|mi_pick"][pos]
            pol["a25"] = c["a25"][pos]
            pol["hyb"] = c["hyb"][pos]
            pol["primary"] = policy(c, gate["t"], gate["delta"])[pos]
            res["mi_acc"] = float((np.abs(mi_pick + o["shift"]) <= 0.5)
                                  .mean())
            chk = {}
            for t_, a_ in (("good", "ag"), ("bad", "ab")):
                z = o[f"off_{t_}"] == 0
                chk[f"pick0_{t_}_maxdiff"] = float(np.abs(
                    o[f"psnr_lsm_{t_}"][z] - c[a_][pos][z]).max()) \
                    if z.any() else None
            same = o["off_good"] == mi_pick
            chk["same_as_mi_good_maxdiff"] = float(np.abs(
                lg[same] - c["hg"][pos][same]).max()) if same.any() else None
            chk["same_as_mi_good_share"] = float(same.mean())
            res["checks"] = chk
            res["diff"] = {f"lsm-{b}": boot_ci(pol["lsm"] - pol[b], subj)
                           for b in ("a25", "hyb", "primary")}
        res.update({a: float(v.mean()) for a, v in pol.items()})
        summ["conditions"][name] = res
        for a, v in o.items():
            npz[f"{name.replace('/', '_')}|{a}"] = v
        npz[f"{name.replace('/', '_')}|pos"] = pos
        line = " ".join(f"{a} {res[a]:.3f}" for a in
                        ("lsm_acc", "mi_acc", "a25", "hyb", "primary", "lsm")
                        if a in res)
        print(f"  {name:13s} n {res['n']:5d} {line} "
              f"[{time.time()-tc:.0f}s, total {time.time()-t0:.0f}s]",
              flush=True)
        out_json.write_text(json.dumps(summ, indent=1))
        np.savez_compressed(out_npz, **npz)

    C = summ["conditions"]
    names = list(C)
    pols = [a for a in ("a25", "hyb", "primary", "lsm") if a in C[names[0]]]
    summ["mean"] = {a: float(np.mean([C[n][a] for n in names]))
                    for a in pols}
    if ref is not None and len(names) == 15:
        crit = {
            "a_hit_ge_mi": all(C[n]["lsm_acc"] >= C[n]["mi_acc"]
                               for n in names),
            "b_mean_gt_primary": summ["mean"]["lsm"] > summ["mean"]["primary"],
            "b_mean_gt_31582": summ["mean"]["lsm"] > 31.582,
            "c_worst_vs_a25": float(min(C[n]["lsm"] - C[n]["a25"]
                                        for n in names)),
        }
        crit["c_ok"] = crit["c_worst_vs_a25"] >= -SAFE_DB
        summ["criteria"] = crit
    out_json.write_text(json.dumps(summ, indent=1))
    np.savez_compressed(out_npz, **npz)
    print(f"\nmean over {len(names)} conditions: " + " ".join(
        f"{a} {summ['mean'][a]:.3f}" for a in pols))
    if "criteria" in summ:
        print("criteria:", json.dumps(summ["criteria"]))
    print(f"-> {out_json} (+ .npz)  [{time.time()-t0:.0f}s]")


if __name__ == "__main__":
    main()
