"""Qualitative examples for the paper: re-run the seed-0 networks on one test
item chosen by a fixed rule and save display crops, per-image PSNRs and a
check of every PSNR against the stored per-item value of the reported run.

Inputs (runs/): ctx_test_hyb.npz from
``eval_ctx.py --split test --runs nafnet32_ctx3_anchor_seed0:a25 --hybrid a25
--tag _hyb`` (per-item PSNRs, LOSO, MI pick; valid items in dataset order),
mi_margin_test.npz from scripts/mi_margin.py (per-item NMI of the candidate
slices), and the checkpoints of the 2D blind and oracle networks and a25.

Selection, fixed before looking at any image:
  shown conditions  misalign2, rician/sev, motion/sev
  candidates        valid test items whose slice is in the central third of
                    its subject's slices
  gain              confidence-gated hybrid (good anchor) minus 2D blind,
                    per item and condition, from the stored per-item PSNRs
  score             max over the shown conditions of |percentile rank of the
                    gain within the condition - 0.5|
  item              the candidate with the smallest score (first on ties)
The same item (subject, slice, target, affected source k) is shown in every
condition. Display uses the good anchor (anchor code naming the unaffected
source). Confidence gate G(lam, delta): use the hybrid (MI re-selection fed
to a25) iff loso > lam and the MI margin d_good >= delta, else a25; the gate
decision is the stored one (LOSO from the reported GPU run).

Networks run on CPU in float32 (the reported run used CUDA with bfloat16
autocast), so recomputed PSNRs differ slightly; the largest difference is
reported.

Outputs (runs/examples/): examples.npz (uint8 crops) and examples.json
(meta, windows, PSNRs, checks).

    python scripts/dump_examples.py
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from context import ContextEvalDataset, centre_channels, sub_window  # noqa
from data import (CONTRASTS, EVAL_SEED, MISALIGN, _SliceStore,  # noqa
                  brain_mask, read_split, support_box)
from eval_anchor import load  # noqa
from eval_ctx import hybrid_input, nmi_pick, run_context  # noqa
from eval_uncertainty_full import mmean, src_mask  # noqa

SHOW = [("misalign2", (MISALIGN, 2 / 3)), ("rician/sev", ("rician", 1.0)),
        ("motion/sev", ("motion", 1.0))]


def valid_items(store, items):
    """Validity (metric mask >= 100 px, head_fov protocol) of every item,
    computed per slice exactly as data.metric_mask."""
    cache, out = {}, []
    for i, t in items:
        if i not in cache:
            st = store.slice_contrasts(i)
            box = support_box(st[0]) & support_box(st[1]) & support_box(st[2])
            cache = {i: (st, box)}
        st, box = cache[i]
        out.append(int((brain_mask(st[t]) & box).sum()) >= 100)
    return np.array(out)


def ranks(v):
    r = np.empty(len(v))
    r[np.argsort(v, kind="stable")] = np.arange(len(v))
    return r / max(len(v) - 1, 1)


def q8(v, lo, hi):
    return np.clip(np.round((v - lo) / (hi - lo) * 255), 0, 255) \
        .astype(np.uint8)


@torch.no_grad()
def forward(nets, ds, j, W, Wmi, hwm):
    blind, oracle, a25 = nets
    x, y, target, mask, r, k, shift = ds[j]
    x, y = x[None].float(), y[None].float()[:, 0]
    target = torch.tensor([target])
    r, k = r[None].float(), torch.tensor([int(k)])
    ar = torch.arange(1)
    x2 = x[:, centre_channels(W)]
    mf = (mask[None].float()[:, 0] > 0.5).float()
    ms = src_mask(x2).float()
    xk, xo = x2.clone(), x2.clone()
    xk[ar, k] = 0.0
    xo[ar, 1 - k] = 0.0
    a_good = torch.zeros_like(r)
    a_good[ar, 1 - k] = 1.0
    outs = {"blind": blind(x2, target)[0], "dropk": blind(xk, target)[0],
            "dropo": blind(xo, target)[0],
            "or_true": oracle(x2, target, r)[0],
            "a25_good": a25(sub_window(x, W, hwm), target, a_good)[0]}
    n_w = 2 * W + 1
    anc = 1 - k
    ref = x[ar, anc * n_w + W]
    cands = torch.stack([x[ar, k * n_w + W + d]
                         for d in range(-Wmi, Wmi + 1)], 1)
    pk = nmi_pick(ref, cands)
    off = pk.long() - Wmi
    xh = hybrid_input(x, W, n_w, anc, off, hwm)
    code = torch.zeros_like(r)
    code[ar, anc] = 1.0
    outs["a25h_good"] = a25(xh, target, code)[0]
    outs = {a: v.float()[:, 0] for a, v in outs.items()}
    psnr = {a: float(10 * torch.log10(64.0 / mmean((v - y) ** 2, mf)
                                      .clamp(min=1e-12)))
            for a, v in outs.items()}
    loso = float(mmean((outs["dropk"] - outs["dropo"]).abs(), ms))
    imgs = {a: v[0].numpy() for a, v in outs.items()}
    imgs["y"] = y[0].numpy()
    imgs["src_k"] = x2[0, int(k)].numpy()
    imgs["src_anchor"] = x2[0, 1 - int(k)].numpy()
    imgs["cands"] = cands[0].numpy()
    return imgs, psnr, loso, int(off), float(shift), int(k), \
        int(target), mask[0].numpy() > 0.5


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lam", type=float, default=0.22185763120651247)
    p.add_argument("--delta", type=float, default=0.0042504072189331055)
    p.add_argument("--out", default="runs/examples")
    args = p.parse_args()
    torch.set_num_threads(16)
    t0 = time.time()
    H = np.load(ROOT / "runs/ctx_test_hyb.npz")
    M = np.load(ROOT / "runs/mi_margin_test.npz")
    Wmi = int(M["Wmi"])
    subjects = read_split(ROOT / "splits/test.txt")
    store = _SliceStore(ROOT / "data/slices", subjects)
    W, hwm = 6, 3
    dss = {n: ContextEvalDataset(store=store, condition=c, context=W,
                                 return_shift=True, seed_context=Wmi)
           for n, c in SHOW}
    items = dss["misalign2"].items
    valid = valid_items(store, items)
    vidx = np.flatnonzero(valid)
    print(f"store {len(subjects)} subjects, {len(items)} items, "
          f"{len(vidx)} valid [{time.time()-t0:.0f}s]", flush=True)

    checks, gains = {}, {}
    pos = np.array([store.index[items[j][0]][1] for j in vidx])
    nsl = np.array([store.stacks[store.index[items[j][0]][0]].shape[1]
                    for j in vidx])
    tgt = np.array([items[j][1] for j in vidx])
    sbj = np.array([store.index[items[j][0]][0] for j in vidx])
    kk = np.array([int(np.random.default_rng([EVAL_SEED, items[j][0],
                                              items[j][1]]).integers(0, 2))
                   for j in vidx])
    for name, _ in SHOW:
        key = name.replace("/", "_")
        h = {f.split("|", 1)[1]: H[f] for f in H.files
             if f.split("|", 1)[0] == key}
        m = {f.split("|", 1)[1]: M[f] for f in M.files
             if "|" in f and f.split("|", 1)[0] == key}
        assert len(h["loso"]) == len(vidx), (name, len(h["loso"]), len(vidx))
        assert np.array_equal(h["target"].astype(int), tgt), name
        assert np.array_equal(h["k"].astype(int), kk), name
        assert np.array_equal(h["subj"].astype(int), sbj), name
        n = len(vidx)
        pg = m["nmi_good"].argmax(1)
        dg = m["nmi_good"][np.arange(n), pg] - m["nmi_good"][:, Wmi]
        sg = (h["loso"] > args.lam) & (dg >= args.delta)
        conf = np.where(sg, h["psnr_a25h_good"], h["psnr_a25_good"])
        gains[name] = dict(gain=conf - h["psnr_blind"], sg=sg, dg=dg, h=h,
                           conf=conf)
        checks[f"{name}: pick agree"] = float((pg - Wmi == h["mi_pick"])
                                              .mean())
    cand = (pos >= nsl / 3) & (pos < 2 * nsl / 3)
    score = np.max([np.abs(ranks(g["gain"]) - 0.5)
                    for g in gains.values()], 0)
    score[~cand] = np.inf
    row = int(np.argmin(score))
    j = int(vidx[row])
    i, t = items[j]
    s, si = store.index[i]
    print(f"picked row {row} (item {j}): subject {store.subjects[s]} slice "
          f"{si}/{nsl[row]} target {CONTRASTS[t]} k {kk[row]} score "
          f"{score[row]:.4f}  [{time.time()-t0:.0f}s]", flush=True)

    nets = (load("nafnet32_task2b_blind_seed0", "cpu"),
            load("nafnet32_task2b_oracle_seed0", "cpu"),
            load("nafnet32_ctx3_anchor_seed0", "cpu"))
    assert nets[0].mode == "blind" and nets[1].mode == "oracle" \
        and nets[2].mode == "anchor"
    assert run_context("nafnet32_ctx3_anchor_seed0") == hwm

    st = store.slice_contrasts(i)
    box = support_box(st[0]) & support_box(st[1]) & support_box(st[2])
    rows_, cols_ = np.where(box.any(1))[0], np.where(box.any(0))[0]
    r0, r1 = max(rows_[0] - 4, 0), min(rows_[-1] + 5, 256)
    c0, c1 = max(cols_[0] - 4, 0), min(cols_[-1] + 5, 256)
    win = {}
    for c in range(3):
        v = st[c][brain_mask(st[c]) & box]
        win[CONTRASTS[c]] = [float(np.percentile(v, 0.5)),
                             float(np.percentile(v, 99.5))]
    src = [c for c in range(3) if c != t]
    ck, ca = CONTRASTS[src[kk[row]]], CONTRASTS[src[1 - kk[row]]]
    tw = win[CONTRASTS[t]]
    meta = {"subject": store.subjects[s], "slice": int(si),
            "n_slices": int(nsl[row]), "target": CONTRASTS[t],
            "affected": ck, "anchor": ca, "crop": [int(r0), int(r1),
                                                   int(c0), int(c1)],
            "windows": win, "err_scale": "uint8 = |err| * 127.5, cap 2.0",
            "lam": args.lam, "delta": args.delta, "Wmi": Wmi,
            "rule": __doc__.split("Selection, fixed")[1].split(
                "Networks run")[0], "conditions": {}}
    arrs = {}
    crop = (slice(r0, r1), slice(c0, c1))
    maxdiff = 0.0
    for name, _ in SHOW:
        imgs, ps, loso, off, shift, k, tt, msk = forward(
            nets, dss[name], j, W, Wmi, hwm)
        assert k == kk[row] and tt == t, (name, k, tt)
        g = gains[name]
        h = g["h"]
        use_h = bool(g["sg"][row])
        out_conf = imgs["a25h_good"] if use_h else imgs["a25_good"]
        stored = {a: float(h[f"psnr_{a}"][row]) for a in
                  ("blind", "or_true", "a25_good", "a25h_good")}
        stored["conf"] = float(g["conf"][row])
        ps["conf"] = ps["a25h_good"] if use_h else ps["a25_good"]
        diffs = {a: ps[a] - stored[a] for a in stored}
        maxdiff = max(maxdiff, max(abs(v) for v in diffs.values()))
        key = name.replace("/", "_")
        y = imgs["y"]
        for a, v in (("blind", imgs["blind"]), ("oracle", imgs["or_true"]),
                     ("a25", imgs["a25_good"]), ("conf", out_conf)):
            arrs[f"{key}|{a}"] = q8(v[crop], *tw)
            arrs[f"{key}|err_{a}"] = np.clip(np.round(
                np.abs(v - y)[crop] * 127.5), 0, 255).astype(np.uint8)
        arrs[f"{key}|src_k"] = q8(imgs["src_k"][crop], *win[ck])
        arrs[f"{key}|loso_map"] = np.clip(np.round(np.abs(
            imgs["dropk"] - imgs["dropo"])[crop] * 127.5), 0, 255) \
            .astype(np.uint8)
        if name == "misalign2":
            arrs["y"] = q8(y[crop], *tw)
            arrs["mask"] = msk[crop].astype(np.uint8)
            arrs["src_anchor"] = q8(imgs["src_anchor"][crop], *win[ca])
            arrs["cands"] = q8(imgs["cands"][:, r0:r1, c0:c1], *win[ck])
            arrs["a25h"] = q8(imgs["a25h_good"][crop], *tw)
        meta["conditions"][name] = {
            "shift": shift, "mi_pick": off,
            "mi_pick_stored": int(h["mi_pick"][row]),
            "d_good": float(g["dg"][row]),
            "loso_stored": float(h["loso"][row]), "loso_cpu": loso,
            "gate_reselects": use_h,
            "gain_rank": float(ranks(g["gain"])[row]),
            "psnr_cpu": ps, "psnr_stored": stored, "psnr_diff": diffs,
            "nmi_good": [float(v) for v in M[f"{key}|nmi_good"][row]]}
        print(f"  {name:11s} shift {shift:+.0f} pick {off:+d} loso "
              f"{h['loso'][row]:.3f} d {g['dg'][row]:.4f} gate {use_h} "
              + " ".join(f"{a} {stored[a]:.2f}({diffs[a]:+.3f})"
                         for a in stored), flush=True)
    checks["max |psnr cpu - stored|"] = maxdiff
    meta["checks"] = checks
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "examples.npz", **arrs)
    (out / "examples.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(checks), f"\n-> {out}  [{time.time()-t0:.0f}s]")


if __name__ == "__main__":
    main()
