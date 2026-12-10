"""Pack a pod's results for the long-term archive before the pod is terminated.

Copies every run directory under --runs into a staging folder, keeping
everything except training state that is only needed to resume:
  * best.pt  -> best.pt without the "optimizer" entry (same filename and
                keys otherwise, so every eval script loads it unchanged);
                the model tensors are checked to be bit-identical
  * last.pt  -> dropped (best.pt is what every evaluation reads)
  * everything else (metrics.jsonl, train.log, samples/, eval_*.json, *.npz)
    is copied as is, as are the top-level files of --runs (*.json, *.npz,
    *.log, *.txt).
Writes MANIFEST.txt (sha256 + size of every file) and one uncompressed tar.

    python scripts/archive_runs.py --runs runs --name pod2_v2 \
        --out-dir /workspace/xfer [--extra splits/qc_v2.json ...]
"""
import argparse
import hashlib
import shutil
import tarfile
from pathlib import Path

import torch

DROP = {"last.pt"}


def sha256(p, buf=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(buf):
            h.update(chunk)
    return h.hexdigest()


def strip_ckpt(src, dst):
    ck = torch.load(src, map_location="cpu", weights_only=False)
    if isinstance(ck, dict) and "optimizer" in ck:
        slim = {k: v for k, v in ck.items() if k != "optimizer"}
    else:
        slim = ck
    torch.save(slim, dst)
    back = torch.load(dst, map_location="cpu", weights_only=False)
    for key in ("model", "base", "head"):
        if isinstance(ck, dict) and key in ck:
            a, b = ck[key], back[key]
            assert a.keys() == b.keys(), (src, key)
            for t in a:
                assert torch.equal(a[t], b[t]), (src, key, t)
    return src.stat().st_size, dst.stat().st_size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--name", required=True, help="archive name, e.g. pod2_v2")
    ap.add_argument("--out-dir", default="/workspace/xfer")
    ap.add_argument("--extra", nargs="*", default=[],
                    help="extra files to include (kept at their relative path)")
    args = ap.parse_args()
    runs = Path(args.runs)
    stage = Path(args.out_dir) / f"stage_{args.name}"
    if stage.exists():
        shutil.rmtree(stage)
    dest_runs = stage / "runs"
    dest_runs.mkdir(parents=True)
    saved = 0
    for p in sorted(runs.iterdir()):
        if p.is_file():
            if p.suffix in {".json", ".npz", ".log", ".txt", ".csv"}:
                shutil.copy2(p, dest_runs / p.name)
            continue
        if p.name.startswith("."):
            continue
        d = dest_runs / p.name
        for f in sorted(p.rglob("*")):
            rel = f.relative_to(p)
            if f.is_dir() or f.name in DROP:
                continue
            (d / rel).parent.mkdir(parents=True, exist_ok=True)
            if f.name == "best.pt":
                a, b = strip_ckpt(f, d / rel)
                saved += a - b
                print(f"{p.name}/best.pt {a / 2**20:.0f} MB -> {b / 2**20:.0f} MB",
                      flush=True)
            else:
                shutil.copy2(f, d / rel)
    for e in args.extra:
        q = stage / e
        q.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(e, q)
    files = sorted(f for f in stage.rglob("*") if f.is_file())
    lines = [f"{sha256(f)}  {f.stat().st_size:>12d}  {f.relative_to(stage)}"
             for f in files]
    (stage / "MANIFEST.txt").write_text("\n".join(lines) + "\n")
    tar_path = Path(args.out_dir) / f"{args.name}.tar"
    with tarfile.open(tar_path, "w") as tf:
        tf.add(stage, arcname=args.name)
    total = sum(f.stat().st_size for f in files)
    print(f"{len(files)} files, {total / 2**30:.2f} GB staged "
          f"(optimizer state dropped: {saved / 2**30:.2f} GB) -> {tar_path} "
          f"{tar_path.stat().st_size / 2**30:.2f} GB, sha256 {sha256(tar_path)[:16]}")


if __name__ == "__main__":
    main()
