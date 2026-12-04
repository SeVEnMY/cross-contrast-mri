"""Does detection turn into correction? Gating with the LOSO conflict score.

Detector: leave-one-source-out disagreement of the Task 2b BLIND network,
loso = mean_fg |f(x without source a) - f(x without source b)|, flagged when
above tau = 95th percentile of loso on CLEAN items of the first half of the
subjects (5% false-alarm rate). Correctors: the same blind network with a
source dropped, or the Task 2b ORACLE network with a one-bit anchor flag
(r = 0.4 on the source NOT trusted, 1 on the other; Section 8.4 showed a
constant flag recovers 89-100% of the oracle gain).

LOSO says THAT the sources conflict, not WHICH one is wrong. Policies are
therefore split by where the "which" comes from:

  blind               blind output (no gating)
  oracle_true         oracle with the true r (ceiling)
  always_anchor       anchor known by protocol, flag always applied
  always_anchor_wrong flag always applied, but on the CLEAN source: the case
                      where the protocol reference is the one that got
                      corrupted (a fixed reference contrast is right only
                      when corruption never hits it)
  gate_anchor_known   flagged ? anchor flag on the truly corrupted source : blind
  gate_drop_known     flagged ? blind with the corrupted source dropped : blind
  gate_anchor_guess   flagged ? anchor flag on the GUESSED source : blind
  gate_drop_guess     flagged ? drop the GUESSED source : blind
  gate_anchor_random  flagged ? expected value of a coin-flip anchor : blind

Guess: the source whose removal changes the blind output more (direction of
the rule chosen on the first half of the subjects). Its accuracy is reported
per condition; for misalignment ~0.5 is expected (the two sources are both
genuine slices; nothing in the input says which matches the target grid).

All policy PSNRs are on the second half of the subjects.

    python eval_gating.py
    python eval_gating.py --split test --fit-from runs/gating_val.json

With --fit-from, tau and the guess rule come from that (validation) result
and every subject of --split is reported.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from data import EVAL_SEED, MISALIGN, Task2EvalDataset, _SliceStore, read_split
from eval_uncertainty_full import mmean, src_mask
from reliability import load_checkpoint_model
from train_task2 import autocast

ROOT = Path(__file__).parent
FLAG_R = 0.4


def load(run, dev):
    ck = torch.load(ROOT / "runs" / run / "best.pt", map_location=dev)
    return load_checkpoint_model(ck).to(dev).eval()


@torch.no_grad()
def run_condition(blind, oracle, ds, kk, subj, dev, bs, nw, corrupted):
    dl = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=nw)
    cols, off = {}, 0
    for x, y, target, mask, r in dl:
        n = x.shape[0]
        k = torch.as_tensor(kk[off:off + n], device=dev)
        sb = torch.as_tensor(subj[off:off + n], device=dev)
        off += n
        x, y, target = x.to(dev), y.to(dev)[:, 0], target.to(dev)
        r = r.to(dev).float()
        ar = torch.arange(n, device=dev)
        if corrupted:  # the recomputed k must be the source the dataset hit
            assert bool((r[ar, k] < 1.0).all()), "source index mismatch"
        m = mask.to(dev)[:, 0].float() > 0.5
        mf, ms = m.float(), src_mask(x).float()
        xk, xo = x.clone(), x.clone()
        xk[ar, k] = 0.0
        xo[ar, 1 - k] = 0.0
        ones = torch.ones_like(r)
        rck, rco = ones.clone(), ones.clone()
        rck[ar, k] = FLAG_R
        rco[ar, 1 - k] = FLAG_R
        with autocast(dev):
            outs = {"blind": blind(x, target)[0],
                    "blind_dropk": blind(xk, target)[0],
                    "blind_dropo": blind(xo, target)[0],
                    "or_true": oracle(x, target, r)[0],
                    "or_ones": oracle(x, target, ones)[0],
                    "or_ck": oracle(x, target, rck)[0],
                    "or_co": oracle(x, target, rco)[0]}
        outs = {a: v.float()[:, 0] for a, v in outs.items()}
        valid = m.flatten(1).sum(1) >= 100
        vals = {f"psnr_{a}": 10 * torch.log10(
            64.0 / mmean((p - y) ** 2, mf).clamp(min=1e-12))
            for a, p in outs.items()}
        vals["loso"] = mmean((outs["blind_dropk"] - outs["blind_dropo"]).abs(),
                             ms)
        vals["infl_k"] = mmean((outs["blind"] - outs["blind_dropk"]).abs(), ms)
        vals["infl_o"] = mmean((outs["blind"] - outs["blind_dropo"]).abs(), ms)
        vals["subj"] = sb.float()
        for a, v in vals.items():
            cols.setdefault(a, []).append(v[valid].float().cpu())
    return {a: torch.cat(v).numpy() for a, v in cols.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--blind", default="nafnet32_task2b_blind_seed0")
    p.add_argument("--oracle", default="nafnet32_task2b_oracle_seed0")
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--fit-from", default=None)
    p.add_argument("--tag", default="",
                   help="suffix for the output file, e.g. _seed1")
    p.add_argument("--subjects", type=int, default=None)
    p.add_argument("--limit-items", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    dev = args.device
    torch.backends.cudnn.benchmark = True
    blind, oracle = load(args.blind, dev), load(args.oracle, dev)
    assert blind.mode == "blind" and oracle.mode == "oracle"

    subjects = read_split(ROOT / f"splits/{args.split}.txt")
    if args.subjects:
        subjects = subjects[:args.subjects]
    t0 = time.time()
    store = _SliceStore(ROOT / "data/slices", subjects)
    half = len(subjects) // 2
    std = dict(store=store, limit_items=args.limit_items)
    conds = [("clean", "clean")]
    conds += [(f"misalign{l}", (MISALIGN, s))
              for l, s in (("1", 1 / 3), ("2", 2 / 3), ("3", 1.0))]
    conds += [(f"{a}/sev", (a, 1.0))
              for a in ("rician", "motion", "bias", "ghosting")]
    print(f"gating eval: {len(subjects)} val subjects (tau and guess rule "
          f"fit on first {half}), store {time.time()-t0:.0f}s", flush=True)

    raw = {}
    for name, cond in conds:
        ds = Task2EvalDataset(condition=cond, **std)
        kk = np.array([int(np.random.default_rng([EVAL_SEED, i, t])
                           .integers(0, 2)) for i, t in ds.items])
        subj = np.array([store.index[i][0] for i, _ in ds.items])
        raw[name] = run_condition(blind, oracle, ds, kk, subj, dev,
                                  args.batch_size, args.num_workers,
                                  corrupted=name != "clean")
        o = raw[name]
        print(f"  {name:13s} n {len(o['loso'])} blind {o['psnr_blind'].mean():.3f}"
              f" oracle {o['psnr_or_true'].mean():.3f}  [{time.time()-t0:.0f}s]",
              flush=True)

    corr_names = [n for n in raw if n != "clean"]
    if args.fit_from:
        fitted = json.loads(Path(args.fit_from).read_text())
        A = {n: np.zeros(len(o["subj"]), bool) for n, o in raw.items()}
        tau = float(fitted["tau"])
        more_influential = fitted["guess_rule"].startswith("more")
        acc_a = float("nan")
    else:
        A = {n: o["subj"] < half for n, o in raw.items()}
        tau = float(np.percentile(raw["clean"]["loso"][A["clean"]], 95))
        acc_a = np.concatenate([(raw[n]["infl_k"] > raw[n]["infl_o"])[A[n]]
                                for n in corr_names]).mean()
        more_influential = bool(acc_a >= 0.5)  # rule direction, from half A

    summ = {"split": args.split, "fit_from": args.fit_from,
            "n_subjects": len(subjects), "tau": tau, "guess_rule": "more influential source is corrupted"
            if more_influential else "less influential source is corrupted",
            "conditions": {}}
    pols = ("blind", "oracle_true", "always_anchor", "always_anchor_wrong",
            "gate_anchor_known",
            "gate_drop_known", "gate_anchor_guess", "gate_drop_guess",
            "gate_anchor_random")
    for name, o in raw.items():
        B = ~A[name]
        g = o["infl_k"] > o["infl_o"]
        if not more_influential:
            g = ~g
        flag = o["loso"] > tau
        P = {a: o[f"psnr_{a}"] for a in
             ("blind", "blind_dropk", "blind_dropo", "or_true", "or_ck", "or_co")}
        pol = {"blind": P["blind"], "oracle_true": P["or_true"],
               "always_anchor": P["or_ck"],
               "always_anchor_wrong": P["or_co"],
               "gate_anchor_known": np.where(flag, P["or_ck"], P["blind"]),
               "gate_drop_known": np.where(flag, P["blind_dropk"], P["blind"]),
               "gate_anchor_guess": np.where(
                   flag, np.where(g, P["or_ck"], P["or_co"]), P["blind"]),
               "gate_drop_guess": np.where(
                   flag, np.where(g, P["blind_dropk"], P["blind_dropo"]),
                   P["blind"]),
               "gate_anchor_random": np.where(
                   flag, 0.5 * (P["or_ck"] + P["or_co"]), P["blind"])}
        r = {k: float(v[B].mean()) for k, v in pol.items()}
        r["flag_rate"] = float(flag[B].mean())
        r["guess_acc"] = float(g[B].mean()) if name != "clean" else float("nan")
        r["guess_acc_flagged"] = float(g[B & flag].mean()) \
            if name != "clean" and (B & flag).any() else float("nan")
        gain = r["oracle_true"] - r["blind"]
        r["recovered"] = {k: (r[k] - r["blind"]) / gain if abs(gain) > 0.05
                          else float("nan") for k in pols[2:]}
        r["n_halfB"] = int(B.sum())
        summ["conditions"][name] = r

    print(f"\ntau = {tau:.4f} ("
          + (f"from {args.fit_from}" if args.fit_from else
             "95th pct of clean LOSO, first half") + f"); guess rule: "
          f"{summ['guess_rule']} (fit accuracy {acc_a:.3f})")
    names = list(raw)
    print("\nPSNR, " + ("all subjects" if args.fit_from
                         else "second half of subjects"))
    print(f"  {'policy':20s} " + " ".join(f"{n[:11]:>11s}" for n in names))
    for k in pols:
        print(f"  {k:20s} " + " ".join(
            f"{summ['conditions'][n][k]:11.3f}" for n in names))
    for k in ("flag_rate", "guess_acc", "guess_acc_flagged"):
        print(f"  {k:20s} " + " ".join(
            f"{summ['conditions'][n][k]:11.3f}" for n in names))
    print("\nshare of the oracle gain recovered (misalignment only)")
    for k in pols[2:]:
        print(f"  {k:20s} " + " ".join(
            f"{summ['conditions'][n]['recovered'][k]:11.3f}"
            for n in names if n.startswith("misalign")))
    out = ROOT / "runs" / f"gating_{args.split}{args.tag}.json"
    out.write_text(json.dumps(summ, indent=1))
    print(f"\n-> {out}  [{time.time()-t0:.0f}s]")


if __name__ == "__main__":
    main()
