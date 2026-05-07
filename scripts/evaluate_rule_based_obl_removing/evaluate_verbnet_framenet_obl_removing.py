#!/usr/bin/env python3
"""Evaluate core/non-core obl removal using NLTK VerbNet and FrameNet.

Reads data/processed/obl_removed_cases.csv and for each row removes obl[...] tags
deemed non-core by VerbNet or FrameNet rules. Compares the resulting construction
to the `gt_construction` column and prints the match rate.

This is a lightweight implementation inspired by tmp.py in the repo.
"""

from __future__ import annotations

import csv
import re
import sys
from collections import defaultdict

try:
    from nltk.corpus import framenet as fn
    from nltk.corpus import verbnet
except Exception as e:  # pragma: no cover - runtime environment may differ
    print("Failed importing NLTK corpora (verbnet/framenet):", e, file=sys.stderr)
    print("Make sure NLTK data for verbnet/framenet is installed.")
    verbnet = None
    fn = None


OBL_RE = re.compile(r"obl\[([^\]]+)\]")


def normalize_prep(token: str) -> str:
    """Normalize a prep token like 'to' or 'to-inf' -> 'to'."""
    token = token.strip().lower()
    # keep the head preposition before any dash or colon
    for sep in ("-", ":", ","):
        if sep in token:
            token = token.split(sep, 1)[0]
    return token


def verbnet_allows_prep(lemma: str, prep: str) -> bool:
    """Return True if any VerbNet class for lemma lists `prep` in SYNTAX/PREP.

    If verbnet is unavailable, returns False.
    """
    if verbnet is None:
        return False
    try:
        class_ids = verbnet.classids(lemma)
    except Exception:
        return False

    prep = prep.lower()
    for cid in class_ids:
        try:
            vn_class = verbnet.vnclass(cid)
        except Exception:
            continue
        for frame in vn_class.findall("FRAMES/FRAME"):
            for p in frame.findall("SYNTAX/PREP"):
                allowed = p.attrib.get("value", "").lower()
                # split on whitespace and commas/pipes
                for token in re.split(r"[,|\s]+", allowed):
                    if token and token == prep:
                        return True
    return False


def framenet_marks_prep_core(lemma: str, prep: str) -> bool:
    """Return True if FrameNet shows `prep` associated with a Core FE for lemma.

    Uses the example sentences attached to LUs for the verb lemma. If framenet
    is unavailable, returns False.
    """
    if fn is None:
        return False

    # FrameNet LU lookup: try case-insensitive lemma.v pattern
    try:
        lus = fn.lus(r"(?i)^" + re.escape(lemma) + r"\.v$")
    except Exception:
        return False

    prep = prep.lower()
    for lu in lus:
        # iterate example sentences
        for subcorpus in getattr(lu, "subCorpus", []):
            for sentence in getattr(subcorpus, "sentence", []):
                text = getattr(sentence, "text", "")
                if not text:
                    continue
                stext = text.lower()
                # quick check that prep appears in example sentence
                if f" {prep} " not in stext and not stext.startswith(prep + " "):
                    continue
                # check annotated FEs in the sentence for spans that include the prep
                for annotation in getattr(sentence, "FE", []):
                    if not isinstance(annotation, list):
                        continue
                    for start, end, label in annotation:
                        span = stext[start:end].lower()
                        if span.startswith(prep + " ") or f" {prep} " in span:
                            fe = fn.frame(lu.frame.ID).FE[label]
                            if getattr(fe, "coreType", "") == "Core":
                                return True
    return False


def is_prep_core(lemma: str, prep: str, cache: dict) -> bool:
    key = (lemma.lower(), prep)
    if key in cache:
        return cache[key]
    p = normalize_prep(prep)
    core = False
    if verbnet is not None:
        try:
            core = verbnet_allows_prep(lemma, p)
        except Exception:
            core = False
    if not core and fn is not None:
        try:
            core = framenet_marks_prep_core(lemma, p)
        except Exception:
            core = core
    cache[key] = core
    return core


def predict_construction(original: str, lemma: str, cache: dict) -> str:
    """Remove obl[...] tags judged non-core and return predicted construction."""
    parts = original.split("-")
    out_parts = []
    for part in parts:
        m = OBL_RE.search(part)
        if not m:
            out_parts.append(part)
            continue
        prep_token = m.group(1)
        norm = normalize_prep(prep_token)
        if is_prep_core(lemma, norm, cache):
            out_parts.append(part)
        else:
            # drop this obl because judged non-core
            continue
    return "-".join(out_parts)


def evaluate(csv_path: str) -> None:
    total = 0
    matches = 0
    cache = {}
    per_prep = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0, "tn": 0})

    with open(csv_path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            total += 1
            lemma = row.get("verb", "").strip()
            original = row.get("construction", "").strip()
            gt = row.get("gt_construction", "").strip()
            pred = predict_construction(original, lemma, cache)
            if pred == gt:
                matches += 1
            # record per-prep stats for logging (optional)
            # extract all preps in original
            for m in OBL_RE.finditer(original):
                prep = normalize_prep(m.group(1))
                core = is_prep_core(lemma, prep, cache)
                # compare presence in gt
                in_gt = bool(OBL_RE.search(gt) and any(normalize_prep(x) == prep for x in OBL_RE.findall(gt)))
                if core and in_gt:
                    per_prep[prep]["tp"] += 1
                elif core and not in_gt:
                    per_prep[prep]["fp"] += 1
                elif not core and in_gt:
                    per_prep[prep]["fn"] += 1
                else:
                    per_prep[prep]["tn"] += 1

    print(f"Total rows: {total}")
    print(f"Matches: {matches}")
    acc = matches / total if total else 0.0
    print(f"Match rate: {acc:.4f}")

    # small per-prep summary
    print("\nPer-preposition summary (prep: tp/fp/fn/tn):")
    for prep, stats in sorted(per_prep.items()):
        print(f"{prep}: {stats['tp']}/{stats['fp']}/{stats['fn']}/{stats['tn']}")


if __name__ == "__main__":
    CSV = "data/processed/obl_removed_cases.csv"
    evaluate(CSV)
