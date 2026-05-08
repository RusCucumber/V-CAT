#!/usr/bin/env python3
import csv
from pathlib import Path

p = Path("data/processed/llm_training/val_gt_obl_removed.csv")
if not p.exists():
    raise SystemExit(f"File not found: {p}")

tmp = p.with_suffix(".tmp.csv")

with p.open("r", newline="", encoding="utf-8") as rf, tmp.open("w", newline="", encoding="utf-8") as wf:
    reader = csv.reader(rf)
    writer = csv.writer(wf)
    try:
        header = next(reader)
    except StopIteration:
        # empty file
        writer.writerow(["_row_idx"])
    else:
        writer.writerow(["_row_idx"] + header)
        for i, row in enumerate(reader):
            writer.writerow([i] + row)

# replace original
tmp.replace(p)
print(f"Wrote _row_idx to {p} (rows added: {sum(1 for _ in p.open()) - 1})")
