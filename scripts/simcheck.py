"""Text-overlap check of the paper against the texts of cited papers.

Usage: python scripts/simcheck.py PAPER_TXT OUT_TXT SOURCE.pdf|.txt [...]
Reports every run of >= N consecutive words (default 8) that the paper shares
with a source, after lower-casing and dropping punctuation, and the share of
the paper's words covered by such runs, per source and over all sources.
"""
import re
import subprocess
import sys
import unicodedata
from pathlib import Path

N = 8


def words(text):
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("-\n", "").replace("­", "")
    return re.findall(r"[a-z0-9]+", text.lower())


def read(path):
    p = Path(path)
    if p.suffix == ".pdf":
        return subprocess.run(["pdftotext", "-q", str(p), "-"], capture_output=True,
                              text=True).stdout
    return p.read_text(errors="ignore")


def main():
    paper_txt, out_txt, sources = sys.argv[1], sys.argv[2], sys.argv[3:]
    pw = words(Path(paper_txt).read_text())
    covered_all = [False] * len(pw)
    lines = [f"paper words: {len(pw)}; run length >= {N}"]
    for src in sources:
        sw = words(read(src))
        if len(sw) < 50:
            lines.append(f"\n== {Path(src).name}: no text extracted ({len(sw)} words)")
            continue
        grams = {tuple(sw[i:i + N]) for i in range(len(sw) - N + 1)}
        hit = [tuple(pw[i:i + N]) in grams for i in range(len(pw) - N + 1)]
        covered = [False] * len(pw)
        for i, h in enumerate(hit):
            if h:
                for j in range(i, i + N):
                    covered[j] = True
                    covered_all[j] = True
        spans, i = [], 0
        while i < len(pw):
            if covered[i]:
                j = i
                while j < len(pw) and covered[j]:
                    j += 1
                spans.append((i, j))
                i = j
            else:
                i += 1
        share = 100 * sum(covered) / len(pw)
        lines.append(f"\n== {Path(src).name}: {len(sw)} words, {len(spans)} shared runs, "
                     f"{sum(covered)} paper words ({share:.2f}%)")
        for a, b in spans:
            lines.append(f"  [{b - a:3d}] " + " ".join(pw[a:b]))
    lines.insert(1, f"covered by any source: {sum(covered_all)} words "
                    f"({100 * sum(covered_all) / len(pw):.2f}%)")
    Path(out_txt).write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:2]))


if __name__ == "__main__":
    main()
