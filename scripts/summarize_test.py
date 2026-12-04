"""Print test-split results next to their validation counterparts.
Run from the project root on the pod: python scripts/summarize_test.py"""
import json
from pathlib import Path

R = Path("runs")
W = Path("/workspace/work/runs")
U = R / "nafnet32_unc_blind_seed0"


def L(p):
    return json.loads(Path(p).read_text())


def f(x):
    return f"{x:6.2f}"


print("== GRID (PSNR avg; test [val]) ==")
G = {s: {m: L(R / f"nafnet32_task2b_{m}_seed0/eval_task2_{s}_head_fov.json")
         ["results"] for m in ("blind", "oracle", "inferred")}
     for s in ("test", "val")}
for s in G:
    G[s]["task1"] = L(W / f"nafnet32_task1_seed0/eval_task2_{s}_head_fov.json")["results"]
print(f"{'condition':24s} {'task1':>6s} {'blind':>6s} {'oracl':>6s} {'infer':>6s} "
      f"{'o-b':>6s} | val o-b")
for k in G["test"]["blind"]:
    t = {m: G["test"][m].get(k, {}).get("psnr_avg", float("nan")) for m in G["test"]}
    v = {m: G["val"][m].get(k, {}).get("psnr_avg", float("nan")) for m in G["val"]}
    print(f"{k:24s} {f(t['task1'])} {f(t['blind'])} {f(t['oracle'])} "
          f"{f(t['inferred'])} {t['oracle']-t['blind']:+6.2f} | "
          f"{v['oracle']-v['blind']:+6.2f}")

print("\n== COUNTERFACTUAL r on misalign (test [val]) ==")
C = {s: L(R / f"nafnet32_task2b_oracle_seed0/eval_rcf_{s}_head_fov.json")["results"]
     for s in ("test", "val")}
for lv in ("mild", "moderate", "severe"):
    row = []
    for var in ("true", "const0.4", "ones", "swapped", "noisy0.3"):
        k = f"misalign/{lv}|{var}"
        row.append(f"{var} {C['test'][k]['psnr_avg']:.2f} [{C['val'][k]['psnr_avg']:.2f}]")
    print(f"  {lv:9s} " + "  ".join(row))

print("\n== UNCERTAINTY (test [val]) ==")
Ut = L(U / "eval_uncertainty_full_test.json")
Uv = L(U / "eval_uncertainty_full_val.json")
print(f"  c_clean from val {Ut['pooled']['c_clean']:.3f}")
print(f"  {'condition':13s} AUROC b/loso/tta          rho b/loso/tta         "
      f"pixcorr b/tta  cov90")
for k, r in Ut["conditions"].items():
    v = Uv["conditions"][k]
    au = "/".join(f"{r.get('auroc_'+s, float('nan')):.2f}" for s in ("b", "loso", "tta"))
    auv = "/".join(f"{v.get('auroc_'+s, float('nan')):.2f}" for s in ("b", "loso", "tta"))
    rh = "/".join(f"{r['rho_'+s]:.2f}" for s in ("b", "loso", "tta"))
    print(f"  {k:13s} {au} [{auv}]  {rh}  {r['pr_b']:.2f}/{r['pr_tta']:.2f}  "
          f"{r['cov90_cclean']:.3f} [{v['cov90_cclean']:.3f}]")
p, pv = Ut["pooled"], Uv["pooled"]
print("  POOLED (equal weight per condition) AUROC b/loso/tta "
      + "/".join(f"{p['auroc_'+s]:.2f}" for s in ("b", "loso", "tta"))
      + " [" + "/".join(f"{pv['auroc_'+s]:.2f}" for s in ("b", "loso", "tta"))
      + "]  rho " + "/".join(f"{p['rho_'+s]:.2f}" for s in ("b", "loso", "tta")))

print("\n== GATING, fixed reference (test [val]) ==")
for s in ("test", "val"):
    g = L(R / f"gating_{s}.json")
    print(f"  {s}: tau {g['tau']:.4f}  rule: {g['guess_rule']}")
GT = {s: L(R / f"gating_{s}.json")["conditions"] for s in ("test", "val")}


def fixed(c, name):
    if name.startswith("misalign") or name == "clean":
        return c["always_anchor"], c["gate_anchor_known"]
    return 0.5 * (c["always_anchor"] + c["always_anchor_wrong"]), c["gate_anchor_random"]


print(f"  {'condition':13s} {'blind':>6s} {'always':>6s} {'gate':>6s} {'g-a':>6s} "
      f"{'flag':>5s} {'guess':>5s} | val g-a | wrong-blind  guess-random")
for k, c in GT["test"].items():
    a, gg = fixed(c, k)
    av, gv = fixed(GT["val"][k], k)
    print(f"  {k:13s} {f(c['blind'])} {f(a)} {f(gg)} {gg-a:+6.2f} "
          f"{c['flag_rate']:5.3f} {c['guess_acc']:5.3f} | {gv-av:+6.2f} | "
          f"{c['always_anchor_wrong']-c['blind']:+6.2f}  "
          f"{c['gate_anchor_guess']-c['gate_anchor_random']:+6.3f}")
print("  share of oracle gain recovered on misalign (test):",
      {k: {p: round(v, 2) for p, v in GT['test'][k]['recovered'].items()
           if p in ('always_anchor', 'gate_anchor_known', 'gate_anchor_guess')}
       for k in GT["test"] if k.startswith("misalign")})

print("\n== CALIBRATION on equal terms (test, fitted on all val clean) ==")
CA = L(U / "calib_analysis.json")["test"]
print("  params " + "  ".join(f"{m}: delta {v['delta']:.3f} c {v['c']:.3f}"
                              for m, v in CA["params"].items()))
for k, r in CA["conditions"].items():
    print(f"  {k:13s} " + " | ".join(
        f"{m} {r[m]['cov90']:.3f} {r[m]['nll']:6.3f} {r[m]['width']:.3f}"
        for m in ("b", "tta", "loso")))
