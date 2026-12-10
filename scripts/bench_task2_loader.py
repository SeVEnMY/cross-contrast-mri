"""Throughput of the Task 2 training dataloader (online corruption on CPU).
The GPU needs batch_size / sec_per_step samples per second (NAFNet-width32:
16 / 0.165 = ~97/s); this prints what the loader can supply.

    python scripts/bench_task2_loader.py [--workers 4] [--subjects 12]
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from torch.utils.data import DataLoader  # noqa: E402

from data import Task2TrainDataset, read_split  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--workers", type=int, default=4)
p.add_argument("--subjects", type=int, default=12)
p.add_argument("--batches", type=int, default=150)
a = p.parse_args()

subjects = read_split(ROOT / "splits" / "train.txt")[:a.subjects]
ds = Task2TrainDataset(ROOT / "data" / "slices", subjects, seed=0)
dl = DataLoader(ds, batch_size=16, shuffle=True, num_workers=a.workers,
                drop_last=True)
n, t0 = 0, None
for i, (x, y, target, r) in enumerate(dl):
    if i == 10:            # skip worker start-up
        t0, n = time.time(), 0
    n += x.shape[0]
    if i + 1 >= a.batches + 10:
        break
dt = time.time() - t0
print(f"BENCH workers={a.workers} {n/dt:.0f} samples/s "
      f"({dt/(n/16)*1000:.0f} ms per batch of 16); "
      f"r mean {float(r.mean()):.2f}, x finite {bool(x.isfinite().all())}")
