"""Paired evaluation: anchor-conditioned net vs the reliability-flag policies.

Same items, same corrupted-source index k and same detector as
eval_gating.py, so every number here is paired with the gating table.
Per item:

  blind            Task 2b blind network
  oracle_true      Task 2b oracle network, true r (ceiling)
  or_ck / or_co    oracle network, flag r = 0.4 on source k / on the other
  an_good          anchor net, anchor = 1 - k (the source on the target grid;
                   for intensity artifacts: the reference is the clean one)
  an_bad           anchor net, anchor = k (intensity artifacts only: the
                   reference scan is the corrupted one)
  ctrl             (optional) same fine-tune with the code held at zero
  loso             LOSO score of the blind network (tau from a gating json)

Fixed-reference policies (the reference contrast is set by protocol and
corruption falls on it half the time for intensity artifacts; for
misalignment the reference is on the target grid by definition):

                    misalign       intensity / clean
  always_flag       or_ck          (or_ck + or_co) / 2
  gate_flag         loso>tau ? or_ck : blind     loso>tau ? (or_ck+or_co)/2 : blind
  anchor_net        an_good        (an_good + an_bad) / 2

Differences anchor_net - X are reported with a 95% subject-level
bootstrap interval (items of a subject resampled together).

    python eval_anchor.py --anchor nafnet32_anchorft_seed0 \
        --control nafnet32_anchorft_ctrl_seed0 --split val --tag _ft
    python eval_anchor.py ... --split test --tau-from runs/gating_val.json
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
def run_condition(nets, ds, kk, subj, dev, bs, nw, corrupted):
    blind, oracle, anchor, ctrl = nets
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
        if corrupted:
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
        a_good = torch.zeros_like(r)
        a_good[ar, 1 - k] = 1.0
        a_bad = 1.0 - a_good
        with autocast(dev):
            outs = {"blind": blind(x, target)[0],
                    "blind_dropk": blind(xk, target)[0],
                    "blind_dropo": blind(xo, target)[0],
                    "or_true": oracle(x, target, r)[0],
                    "or_ck": oracle(x, target, rck)[0],
                    "or_co": oracle(x, target, rco)[0],
                    "an_good": anchor(x, target, a_good)[0],
                    "an_bad": anchor(x, target, a_bad)[0]}
            if ctrl is not None:
                outs["ctrl"] = ctrl(x, target, torch.zeros_like(r))[0]
        outs = {a: v.float()[:, 0] for a, v in outs.items()}
        valid = m.flatten(1).sum(1) >= 100
        vals = {f"psnr_{a}": 10 * torch.log10(
            64.0 / mmean((p - y) ** 2, mf).clamp(min=1e-12))
            for a, p in outs.items()}
        vals["loso"] = mmean((outs["blind_dropk"] - outs["blind_dropo"]).abs(),
                             ms)
        vals["subj"] = sb.float()
        vals["target"] = target.float()
        for a, v in vals.items():
            cols.setdefault(a, []).append(v[valid].float().cpu())
    return {a: torch.cat(v).numpy() for a, v in cols.items()}


def boot_ci(d, subj, n_boot=2000, seed=0):
    """Item-weighted mean of d with a subject-cluster bootstrap 95% CI."""
    us, inv = np.unique(subj, return_inverse=True)
    s = np.bincount(inv, weights=d)
    c = np.bincount(inv).astype(float)
    g = np.random.default_rng(seed)
    idx = g.integers(0, len(us), size=(n_boot, len(us)))
    bs = s[idx].sum(1) / c[idx].sum(1)
    return float(d.mean()), float(np.percentile(bs, 2.5)), \
        float(np.percentile(bs, 97.5))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--anchor", required=True)
    p.add_argument("--control", default=None)
    p.add_argument("--blind", default="nafnet32_task2b_blind_seed0")
    p.add_argument("--oracle", default="nafnet32_task2b_oracle_seed0")
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--tau-from", default="runs/gating_val.json")
    p.add_argument("--tag", default="")
    p.add_argument("--subjects", type=int, default=None)
    p.add_argument("--limit-items", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    dev = args.device
    torch.backends.cudnn.benchmark = True
    torch.set_num_threads(2)  # shares a 12.75-core quota with other jobs
    blind, oracle = load(args.blind, dev), load(args.oracle, dev)
    anchor = load(args.anchor, dev)
    ctrl = load(args.control, dev) if args.control else None
    assert blind.mode == "blind" and oracle.mode == "oracle"
    assert anchor.mode == "anchor"
    tau = float(json.loads((ROOT / args.tau_from).read_text())["tau"])

    subjects = read_split(ROOT / f"splits/{args.split}.txt")
    if args.subjects:
        subjects = subjects[:args.subjects]
    t0 = time.time()
    store = _SliceStore(ROOT / "data/slices", subjects)
    std = dict(store=store, limit_items=args.limit_items)
    conds = [("clean", "clean")]
    conds += [(f"misalign{l}", (MISALIGN, s))
              for l, s in (("1", 1 / 3), ("2", 2 / 3), ("3", 1.0))]
    conds += [(f"{a}/sev", (a, 1.0))
              for a in ("rician", "motion", "bias", "ghosting")]
    conds += [(f"{a}/mod", (a, 2 / 3))
              for a in ("rician", "motion", "bias", "ghosting")]
    print(f"anchor eval ({args.split}, {len(subjects)} subjects, tau "
          f"{tau:.4f} from {args.tau_from}), store {time.time()-t0:.0f}s",
          flush=True)

    summ = {"split": args.split, "anchor": args.anchor,
            "control": args.control, "blind": args.blind,
            "oracle": args.oracle, "tau": tau, "tau_from": args.tau_from,
            "n_subjects": len(subjects), "conditions": {}}
    for name, cond in conds:
        ds = Task2EvalDataset(condition=cond, **std)
        kk = np.array([int(np.random.default_rng([EVAL_SEED, i, t])
                           .integers(0, 2)) for i, t in ds.items])
        subj = np.array([store.index[i][0] for i, _ in ds.items])
        o = run_condition((blind, oracle, anchor, ctrl), ds, kk, subj, dev,
                          args.batch_size, args.num_workers,
                          corrupted=name != "clean")
        P = {a[5:]: v for a, v in o.items() if a.startswith("psnr_")}
        flag = o["loso"] > tau
        mis = name.startswith("misalign")
        fixed = P["or_ck"] if mis else 0.5 * (P["or_ck"] + P["or_co"])
        pol = {"blind": P["blind"], "oracle_true": P["or_true"],
               "always_flag": fixed,
               "gate_flag": np.where(flag, fixed, P["blind"]),
               "anchor_net": P["an_good"] if mis
               else 0.5 * (P["an_good"] + P["an_bad"]),
               "anchor_net_refclean": P["an_good"],
               "anchor_net_refcorrupt": P["an_bad"],
               "flag_refclean": P["or_ck"], "flag_refcorrupt": P["or_co"]}
        if ctrl is not None:
            pol["control_ft"] = P["ctrl"]
        res = {a: float(v.mean()) for a, v in pol.items()}
        res["flag_rate"] = float(flag.mean())
        res["n"] = int(len(flag))
        res["diff"] = {}
        for ref in ("blind", "always_flag", "gate_flag", "oracle_true") + \
                (("control_ft",) if ctrl is not None else ()):
            res["diff"][f"anchor_net-{ref}"] = boot_ci(
                pol["anchor_net"] - pol[ref], o["subj"])
        res["per_target"] = {
            int(t): {a: float(pol[a][o["target"] == t].mean())
                     for a in ("blind", "always_flag", "anchor_net")}
            for t in range(3)}
        summ["conditions"][name] = res
        d = res["diff"]
        print(f"  {name:13s} n {res['n']:5d} blind {res['blind']:.3f} "
              f"oracle {res['oracle_true']:.3f} always {res['always_flag']:.3f}"
              f" gate {res['gate_flag']:.3f} ANCHOR {res['anchor_net']:.3f}"
              + (f" ctrl {res['control_ft']:.3f}" if ctrl else "")
              + f" | a-b {d['anchor_net-blind'][0]:+.3f} "
              f"[{d['anchor_net-blind'][1]:+.3f},{d['anchor_net-blind'][2]:+.3f}]"
              f"  [{time.time()-t0:.0f}s]", flush=True)

    names = list(summ["conditions"])
    print("\nPSNR (dB), all items of the split")
    rows = ["blind", "oracle_true", "always_flag", "gate_flag", "anchor_net",
            "anchor_net_refclean", "anchor_net_refcorrupt"] + \
        (["control_ft"] if ctrl else [])
    print(f"  {'policy':22s} " + " ".join(f"{n[:11]:>11s}" for n in names))
    for k in rows:
        print(f"  {k:22s} " + " ".join(
            f"{summ['conditions'][n][k]:11.3f}" for n in names))
    print("\nanchor_net minus X: mean [95% subject bootstrap]")
    for ref in summ["conditions"]["clean"]["diff"]:
        print(f"  {ref:26s} " + " ".join(
            "{:+.2f}[{:+.2f},{:+.2f}]".format(*summ['conditions'][n]['diff'][ref])
            for n in names))
    out = ROOT / "runs" / f"anchor_{args.split}{args.tag}.json"
    out.write_text(json.dumps(summ, indent=1))
    print(f"\n-> {out}  [{time.time()-t0:.0f}s]")


if __name__ == "__main__":
    main()
