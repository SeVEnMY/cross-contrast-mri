"""Paired evaluation of context ("2.5D") and anchor models against the 2D
Task 2b blind / oracle networks and the reliability-flag policies.

Same items, same affected source k, same corruptions and the same LOSO
detector as eval_gating.py / eval_anchor.py: the 2D networks read the
centre channels of the context input, which are bit-identical to the 2D
datasets (context.py), so the blind / oracle / flag numbers here reproduce
eval_anchor.py's exactly (a built-in check).

Per item, base passes (2D, as in eval_anchor.py):
  blind, blind_dropk, blind_dropo, or_true, or_ck, or_co, loso
Per extra run (``--runs``; mode and window read from its config):
  anchor mode   <alias>_good (anchor = 1 - k), <alias>_bad (anchor = k)
  blind mode    <alias>
Policies (fixed reference, as in eval_anchor.py):
                  misalign        intensity / clean
  always_flag     or_ck           (or_ck + or_co) / 2
  gate_flag       loso>tau ? always_flag : blind
  <anchor alias>  <alias>_good    (<alias>_good + <alias>_bad) / 2
  <blind alias>   <alias>
  mi_blind        mi_good         (mi_good + mi_bad) / 2
Classical baseline (needs W >= 1): knowing the anchor, re-select the other
source's slice as the one of its 2W+1 window with the highest normalised
mutual information with the anchor's centre slice (32-bin joint histogram
over the anchor's foreground), then run the 2D blind network on the pair
(mi_good: anchor = 1 - k, mi_bad: anchor = k). ``mi_acc`` is how often the
good-anchor pick is the right slice (|picked offset + shift| <= 0.5; the
centre for unshifted conditions).
Extra eval-only conditions misalign_f05/f15/f25: non-integer offsets of
0.5 / 1.5 / 2.5 slices (linear interpolation of the two neighbours, so the
right slice is not in the window): robustness to partial volume.
Hybrid (``--hybrid <anchor alias>``, e.g. a25): MI re-selection followed by
the anchor network. The other source's window is re-centred on the MI pick
(offset p in -W..W) and the anchor network reads it with the anchor's
centred window and the anchor code (<alias>h_good / <alias>h_bad). This
needs slices up to W + Wm from the centre, so the dataset is built with
half-width W + Wm and seed_context = W: its central 2W+1 slices are
bit-identical to the plain run's, so every other number reproduces it.
Policies:
  hyb             <alias>h_good (misalign), (h_good + h_bad) / 2 otherwise
  gate_hyb        loso>tau ? hyb : <alias>
  gate_mi         loso>tau ? mi_blind : blind

    python eval_ctx.py --split val --runs nafnet32_ctx3_anchor_seed0:a25 \
        --hybrid a25 --tag _hyb

Differences are reported with a 95% subject-cluster bootstrap interval.
Per-item PSNRs are saved next to the JSON (``.npz``) for later policies.

    python eval_ctx.py --split val --runs nafnet32_anchorft_seed0:aft,\
nafnet32_ctx3_blind_seed0:b25,nafnet32_ctx3_anchor_seed0:a25 \
        --pairs a25:b25,a25:aft --tag _ctx
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from context import FRAC, ContextEvalDataset, centre_channels, sub_window
from data import EVAL_SEED, MISALIGN, _SliceStore, read_split
from eval_anchor import FLAG_R, boot_ci, load
from eval_uncertainty_full import mmean, src_mask
from train_task2 import autocast

ROOT = Path(__file__).parent


def run_context(run):
    ck = torch.load(ROOT / "runs" / run / "best.pt", map_location="cpu")
    return int(ck["config"]["task2"].get("context", 0))


def nmi_pick(ref, cands, nb=32):
    """Index (B,) of the candidate slice (B, C, H, W) with the highest
    normalised mutual information (H(a)+H(b))/H(a,b) with ``ref`` (B, H, W),
    over ``ref``'s foreground."""
    B, C = cands.shape[:2]
    fg = src_mask(ref[:, None]).flatten(1).float()            # (B, P)

    def quant(v):
        f = v.flatten(-2)
        lo, hi = f.amin(-1, keepdim=True), f.amax(-1, keepdim=True)
        return ((f - lo) / (hi - lo + 1e-6) * (nb - 1)).round().long() \
            .clamp(0, nb - 1)

    idx = quant(ref)[:, None, :] * nb + quant(cands)          # (B, C, P)
    w = fg[:, None, :].expand(B, C, fg.shape[1]).contiguous()
    joint = torch.zeros(B, C, nb * nb, device=ref.device)
    joint.scatter_add_(2, idx, w)
    p = joint.view(B, C, nb, nb)
    p = p / p.sum((-1, -2), keepdim=True).clamp(min=1)

    def ent(q, dims):
        return -(q * torch.log(q.clamp(min=1e-12))).sum(dims)

    nmi = (ent(p.sum(-1), -1) + ent(p.sum(-2), -1)) / \
        ent(p, (-1, -2)).clamp(min=1e-6)
    return nmi.argmax(1)


def hybrid_input(x, W, n_w, anc, off, wm):
    """(B, 2(2wm+1), H, W) input for the anchor network: the anchor source's
    window centred, the other source's window centred on ``off`` (B,),
    per-source layout as in the dataset (source 0 first). Needs
    |off| + wm <= W."""
    e = torch.arange(-wm, wm + 1, device=x.device)
    base = (W + e)[None]                                       # (1, 2wm+1)
    other = 1 - anc
    idx_a = anc[:, None] * n_w + base
    idx_o = other[:, None] * n_w + base + off[:, None]
    idx0 = torch.where((anc == 0)[:, None], idx_a, idx_o)
    idx1 = torch.where((anc == 1)[:, None], idx_a, idx_o)
    idx = torch.cat([idx0, idx1], 1)
    return torch.gather(
        x, 1, idx[:, :, None, None].expand(-1, -1, x.shape[2], x.shape[3]))


@torch.no_grad()
def run_condition(blind, oracle, extras, ds, W, dev, bs, nw, corrupted,
                  Wmi=None, hybrid=None):
    """W: half-width of the dataset windows; Wmi: half-width of the MI
    candidate window (default W); hybrid: (alias, net, wm) or None."""
    Wmi = W if Wmi is None else Wmi
    dl = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=nw)
    cc = centre_channels(W)
    n_w = 2 * W + 1
    cols = {}
    for x, y, target, mask, r, k, shift in dl:
        n = x.shape[0]
        x, y, target = x.to(dev), y.to(dev)[:, 0], target.to(dev)
        r, k = r.to(dev).float(), k.to(dev).long()
        shift = shift.to(dev).float()
        ar = torch.arange(n, device=dev)
        if corrupted:
            assert bool((r[ar, k] < 1.0).all()), "source index mismatch"
        x2 = x[:, cc]
        m = mask.to(dev)[:, 0].float() > 0.5
        mf, ms = m.float(), src_mask(x2).float()
        xk, xo = x2.clone(), x2.clone()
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
            outs = {"blind": blind(x2, target)[0],
                    "blind_dropk": blind(xk, target)[0],
                    "blind_dropo": blind(xo, target)[0],
                    "or_true": oracle(x2, target, r)[0],
                    "or_ck": oracle(x2, target, rck)[0],
                    "or_co": oracle(x2, target, rco)[0]}
            for alias, (net, wm) in extras.items():
                xm = sub_window(x, W, wm)
                if net.mode == "anchor":
                    outs[f"{alias}_good"] = net(xm, target, a_good)[0]
                    outs[f"{alias}_bad"] = net(xm, target, a_bad)[0]
                else:
                    outs[alias] = net(xm, target)[0]
        picks = {}
        if Wmi >= 1:
            for tag, anc in (("good", 1 - k), ("bad", k)):
                other = 1 - anc
                xs = x.float()
                ref = xs[ar, anc * n_w + W]
                cands = torch.stack([xs[ar, other * n_w + W + d]
                                     for d in range(-Wmi, Wmi + 1)], 1)
                pk = nmi_pick(ref, cands)
                xm2 = x2.clone()
                xm2[ar, other] = cands[ar, pk].to(x2.dtype)
                with autocast(dev):
                    outs[f"mi_{tag}"] = blind(xm2, target)[0]
                off = pk.long() - Wmi
                picks[tag] = off.float()
                if hybrid is not None:
                    halias, hnet, hwm = hybrid
                    xh = hybrid_input(x, W, n_w, anc, off, hwm)
                    code = torch.zeros_like(r)
                    code[ar, anc] = 1.0
                    with autocast(dev):
                        outs[f"{halias}h_{tag}"] = hnet(xh, target, code)[0]
        outs = {a: v.float()[:, 0] for a, v in outs.items()}
        valid = m.flatten(1).sum(1) >= 100
        vals = {f"psnr_{a}": 10 * torch.log10(
            64.0 / mmean((p - y) ** 2, mf).clamp(min=1e-12))
            for a, p in outs.items()}
        vals["loso"] = mmean((outs["blind_dropk"] - outs["blind_dropo"]).abs(),
                             ms)
        vals["target"] = target.float()
        vals["k"] = k.float()
        vals["shift"] = shift
        if picks:
            vals["mi_pick"] = picks["good"]
            vals["mi_hit"] = ((picks["good"] + shift).abs() <= 0.5).float()
        for a, v in vals.items():
            cols.setdefault(a, []).append(v[valid].float().cpu())
        cols.setdefault("_valid_idx", []).append(valid.cpu())
    out = {a: torch.cat(v).numpy() for a, v in cols.items()}
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", required=True,
                   help="comma list of run[:alias] (anchor or blind mode)")
    p.add_argument("--pairs", default="",
                   help="comma list of a:b policy pairs to difference")
    p.add_argument("--blind", default="nafnet32_task2b_blind_seed0")
    p.add_argument("--oracle", default="nafnet32_task2b_oracle_seed0")
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--tau-from", default="runs/gating_val.json")
    p.add_argument("--tag", default="")
    p.add_argument("--hybrid", default="",
                   help="alias of an anchor-mode run in --runs: MI "
                        "re-selection, then that network (see docstring)")
    p.add_argument("--subjects", type=int, default=None)
    p.add_argument("--limit-items", type=int, default=None)
    p.add_argument("--conditions", default=None,
                   help="comma list of condition names (default: all 15)")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    dev = args.device
    torch.backends.cudnn.benchmark = True
    blind, oracle = load(args.blind, dev), load(args.oracle, dev)
    assert blind.mode == "blind" and oracle.mode == "oracle"
    extras = {}
    for spec in args.runs.split(","):
        run, _, alias = spec.partition(":")
        alias = alias or run.replace("nafnet32_", "").replace("_seed0", "")
        net = load(run, dev)
        assert net.mode in ("anchor", "blind"), (run, net.mode)
        extras[alias] = (net, run_context(run))
    Wmi = max([wm for _, wm in extras.values()] + [0])
    hybrid = None
    W = Wmi
    if args.hybrid:
        hnet, hwm = extras[args.hybrid]
        assert hnet.mode == "anchor" and Wmi >= 1, (args.hybrid, hnet.mode)
        hybrid = (args.hybrid, hnet, hwm)
        W = Wmi + hwm
    tau = float(json.loads((ROOT / args.tau_from).read_text())["tau"])

    subjects = read_split(ROOT / f"splits/{args.split}.txt")
    if args.subjects:
        subjects = subjects[:args.subjects]
    t0 = time.time()
    store = _SliceStore(ROOT / "data/slices", subjects)
    conds = [("clean", "clean")]
    conds += [(f"misalign{l}", (MISALIGN, s))
              for l, s in (("1", 1 / 3), ("2", 2 / 3), ("3", 1.0))]
    conds += [(f"{a}/sev", (a, 1.0))
              for a in ("rician", "motion", "bias", "ghosting")]
    conds += [(f"{a}/mod", (a, 2 / 3))
              for a in ("rician", "motion", "bias", "ghosting")]
    conds += [(f"misalign_f{int(o * 10):02d}", (FRAC, o))
              for o in (0.5, 1.5, 2.5)]
    if args.conditions:
        keep = set(args.conditions.split(","))
        conds = [c for c in conds if c[0] in keep]
    print(f"ctx eval ({args.split}, {len(subjects)} subjects, W={W}, "
          f"MI window {Wmi}, hybrid {args.hybrid or '-'}, runs "
          + ", ".join(f"{a}={'A' if n.mode == 'anchor' else 'B'}{wm}"
                      for a, (n, wm) in extras.items())
          + f", tau {tau:.4f}), store {time.time()-t0:.0f}s", flush=True)

    pairs = [tuple(q.split(":")) for q in args.pairs.split(",") if q]
    summ = {"split": args.split, "blind": args.blind, "oracle": args.oracle,
            "runs": {a: {"mode": n.mode, "context": wm}
                     for a, (n, wm) in extras.items()},
            "tau": tau, "tau_from": args.tau_from,
            "dataset_W": W, "mi_W": Wmi, "hybrid": args.hybrid or None,
            "n_subjects": len(subjects), "conditions": {}}
    npz = {}
    out = ROOT / "runs" / f"ctx_{args.split}{args.tag}.json"
    for name, cond in conds:
        ds = ContextEvalDataset(store=store, condition=cond,
                                limit_items=args.limit_items, context=W,
                                return_shift=True, seed_context=Wmi)
        subj_all = np.array([store.index[i][0] for i, _ in ds.items])
        o = run_condition(blind, oracle, extras, ds, W, dev,
                          args.batch_size, args.num_workers,
                          corrupted=name != "clean", Wmi=Wmi, hybrid=hybrid)
        o["subj"] = subj_all[o.pop("_valid_idx")]
        P = {a[5:]: v for a, v in o.items() if a.startswith("psnr_")}
        flag = o["loso"] > tau
        mis = name.startswith("misalign")
        fixed = P["or_ck"] if mis else 0.5 * (P["or_ck"] + P["or_co"])
        pol = {"blind": P["blind"], "oracle_true": P["or_true"],
               "always_flag": fixed,
               "gate_flag": np.where(flag, fixed, P["blind"])}
        for alias, (net, _) in extras.items():
            if net.mode == "anchor":
                g, b = P[f"{alias}_good"], P[f"{alias}_bad"]
                pol[alias] = g if mis else 0.5 * (g + b)
                pol[f"{alias}_refclean"] = g
                pol[f"{alias}_refcorrupt"] = b
            else:
                pol[alias] = P[alias]
        refs = ["blind", "always_flag", "gate_flag", "oracle_true"]
        if "mi_good" in P:
            pol["mi_blind"] = P["mi_good"] if mis else \
                0.5 * (P["mi_good"] + P["mi_bad"])
            pol["gate_mi"] = np.where(flag, pol["mi_blind"], P["blind"])
            refs.append("mi_blind")
        hyb_pols = []
        if hybrid is not None:
            ha = hybrid[0]
            hg, hb = P[f"{ha}h_good"], P[f"{ha}h_bad"]
            pol["hyb"] = hg if mis else 0.5 * (hg + hb)
            pol["gate_hyb"] = np.where(flag, pol["hyb"], pol[ha])
            hyb_pols = ["hyb", "gate_hyb"]
        res = {a: float(v.mean()) for a, v in pol.items()}
        res["flag_rate"] = float(flag.mean())
        res["n"] = int(len(flag))
        if "mi_hit" in o:
            res["mi_acc"] = float(o["mi_hit"].mean())
        res["diff"] = {}
        for alias in extras:
            for ref in refs:
                res["diff"][f"{alias}-{ref}"] = boot_ci(
                    pol[alias] - pol[ref], o["subj"])
        if "mi_blind" in pol:
            res["diff"]["mi_blind-blind"] = boot_ci(
                pol["mi_blind"] - pol["blind"], o["subj"])
        for a in hyb_pols:
            for ref in refs + [hybrid[0], "gate_mi"]:
                res["diff"][f"{a}-{ref}"] = boot_ci(pol[a] - pol[ref],
                                                    o["subj"])
        if hyb_pols:
            res["diff"]["gate_hyb-hyb"] = boot_ci(
                pol["gate_hyb"] - pol["hyb"], o["subj"])
        for a, b in pairs:
            res["diff"][f"{a}-{b}"] = boot_ci(pol[a] - pol[b], o["subj"])
        res["per_target"] = {
            int(t): {a: float(pol[a][o["target"] == t].mean())
                     for a in ["blind", "always_flag"] + list(extras)
                     + hyb_pols}
            for t in range(3)}
        summ["conditions"][name] = res
        for a, v in o.items():
            npz[f"{name.replace('/', '_')}|{a}"] = v
        line = " ".join(f"{a} {res[a]:.3f}" for a in
                        ["blind", "oracle_true", "always_flag", "gate_flag"]
                        + [a for a in ("mi_blind", "gate_mi", "mi_acc")
                           if a in res]
                        + list(extras) + hyb_pols)
        print(f"  {name:13s} n {res['n']:5d} {line}  [{time.time()-t0:.0f}s]",
              flush=True)
        # partial results after every condition (a long run may be cut)
        out.write_text(json.dumps(summ, indent=1))
        np.savez_compressed(out.with_suffix(".npz"), **npz)

    names = list(summ["conditions"])
    rows = ["blind", "oracle_true", "always_flag", "gate_flag"] + \
        [a for a in summ["conditions"][names[0]]
         if a not in ("blind", "oracle_true", "always_flag", "gate_flag",
                      "flag_rate", "n", "diff", "per_target")]
    print("\nPSNR (dB), all items of the split")
    print(f"  {'policy':22s} " + " ".join(f"{n[:11]:>11s}" for n in names))
    for k in rows:
        print(f"  {k:22s} " + " ".join(
            f"{summ['conditions'][n][k]:11.3f}" for n in names))
    print("\ndifferences: mean [95% subject bootstrap]")
    for ref in summ["conditions"][names[0]]["diff"]:
        print(f"  {ref:26s} " + " ".join(
            "{:+.2f}[{:+.2f},{:+.2f}]".format(
                *summ["conditions"][n]["diff"][ref]) for n in names))
    out.write_text(json.dumps(summ, indent=1))
    np.savez_compressed(out.with_suffix(".npz"), **npz)
    print(f"\n-> {out} (+ .npz)  [{time.time()-t0:.0f}s]")


if __name__ == "__main__":
    main()
