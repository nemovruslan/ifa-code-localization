"""Повний метод на бенчмарку HybridCodeAuthorship з розбивкою тесту так, як
у Table 2 статті (LREC 2026): за генератором (ModelId) × підмножиною рядків
(усі / Trivial / Nontrivial). Той самий поділ і операційна точка, що в
hcab_ablation.py (train/val/test, seed 42; поріг і згладжування — з val).
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np

from core.features.baseline import BaselineExtractor
from core.features.crosslinks import CrossLinkExtractor
from core.models import zoo
from hcab_ablation import FULL_MODELS
from hcab_benchmark import (build_scorer, collect_line_scores, load_records,
                            neighbor_smooth, tune_op_point, _rebuild_and_lines)


def collect_with_generator(df_part, scorer, ctx, min_lines, window_size):
    """Як collect_line_scores, але зберігає ModelId кожного файлу."""
    out = []
    for _, row in df_part.iterrows():
        text, spans, labels, nontrivial = _rebuild_and_lines(row)
        if len(labels) < min_lines or len(text) < window_size:
            continue
        if not any(labels) or all(labels):
            continue
        wins = [text[max(0, s - ctx):min(len(text), e + ctx)] for (s, e) in spans]
        ls = [float(v) for v in scorer(wins)]
        out.append((ls, labels, nontrivial, str(row["ModelId"])))
    return out


def metrics_subset(files, smooth_k, decision, subset):
    """Мікро-усереднені P/R/F1 (positive = AI) на підмножині рядків:
    subset ∈ {'all', 'trivial', 'nontrivial'}."""
    TP = FP = FN = TN = 0
    for ls, labels, nontriv, _ in files:
        sm = neighbor_smooth(ls, smooth_k)
        for sc, tr, nt in zip(sm, labels, nontriv):
            if subset == "nontrivial" and not nt:
                continue
            if subset == "trivial" and nt:
                continue
            pr = sc < decision
            if tr and pr: TP += 1
            elif tr and not pr: FN += 1
            elif not tr and pr: FP += 1
            else: TN += 1
    prec = TP / (TP + FP) if TP + FP else 0.0
    rec = TP / (TP + FN) if TP + FN else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return dict(f1=f1, precision=prec, recall=rec, n_lines=TP + FP + FN + TN,
                n_ai=TP + FN)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Повний метод на HCAB: генератор × підмножина рядків")
    p.add_argument("--data", required=True)
    p.add_argument("--out", default="results_localization")
    p.add_argument("--train-records", type=int, default=1500)
    p.add_argument("--val-records", type=int, default=400)
    p.add_argument("--test-records", type=int, default=500)
    p.add_argument("--window-size", type=int, default=260)
    p.add_argument("--stride", type=int, default=55)
    p.add_argument("--threshold", type=float, default=0.15)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--min-lines", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--ctx", type=int, default=80)
    args = p.parse_args(argv)

    print("Завантаження бенчмарку...")
    df = load_records(Path(args.data), limit=0)
    df = df[df["AICodeTier"].isin(["Unit Test Passed", "AST Parsable"])].reset_index(drop=True)
    rng = np.random.default_rng(args.seed)
    idx = rng.permutation(len(df))
    nt, nv = args.train_records, args.val_records
    train_df = df.iloc[idx[:nt]]
    val_df = df.iloc[idx[nt:nt + nv]]
    test_df = df.iloc[idx[nt + nv:nt + nv + args.test_records]]
    print(f"Записів: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")
    print("Генератори у тесті:", dict(test_df["ModelId"].value_counts()))

    base_cfg = dict(window_size=args.window_size, stride=args.stride,
                    threshold=args.threshold, epochs=args.epochs, models=FULL_MODELS)
    prog = lambda m: print("  " + m, flush=True)
    extractors = [BaselineExtractor(), CrossLinkExtractor(ranks=(1, 2, 3), max_distance=5)]
    scorer, dsz = build_scorer(train_df, base_cfg, extractors, prog)
    print(f"  словник: {dsz}")

    val_files = collect_line_scores(val_df, scorer, args.ctx, args.min_lines, args.window_size)
    _, k, dec = tune_op_point(val_files)
    print(f"  операційна точка з val: smooth={k} поріг={dec:.2f}")
    test_files = collect_with_generator(test_df, scorer, args.ctx, args.min_lines, args.window_size)

    gens = ["ALL"] + sorted({f[3] for f in test_files})
    rows = []
    for g in gens:
        part = test_files if g == "ALL" else [f for f in test_files if f[3] == g]
        for subset in ("all", "trivial", "nontrivial"):
            m = metrics_subset(part, k, dec, subset)
            rows.append(dict(generator=g, subset=subset, n_files=len(part), **m))

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "hcab_by_generator.csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["generator", "subset", "n_files", "n_lines",
                                          "n_ai", "precision", "recall", "f1"])
        w.writeheader()
        for r in rows:
            w.writerow({kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in r.items()})

    print("\n═══ ПОВНИЙ МЕТОД: генератор × підмножина рядків (line-level, positive = AI) ═══")
    print(f"  {'генератор':28s} {'рядки':11s} файлів  рядків   P      R      F1")
    for r in rows:
        print(f"  {r['generator']:28s} {r['subset']:11s} {r['n_files']:5d} {r['n_lines']:8d} "
              f"{r['precision']:.3f}  {r['recall']:.3f}  {r['f1']:.3f}")
    print(f"  Збережено: {csv_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
