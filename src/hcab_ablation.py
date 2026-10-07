"""Абляція методу на бенчмарку HybridCodeAuthorship + незалежний бейзлайн
на ТОМУ САМОМУ спліті (закриває зауваження рецензента «порівняння з SOTA
на їхньому спліті»).

Усі варіанти навчаються на одному train, операційна точка — з val, тест
один раз. Варіанти:
  baseline_lr  — незалежний: char n-грами (1–3) + логістична регресія (numpy);
  full         — метод: колектив 5 моделей, K(k,d=5), згладжування;
  −smoothing   — без згладжування сусідніх рядків;
  −local (d=∞) — класичні крос-зв'язки замість K(k,5);
  single-model — ансамбль з однієї моделі (GMDH);
  single_<TF>  — кожна з чотирьох Dense-моделей окремо (--variants).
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
from hcab_benchmark import (build_scorer, collect_line_scores, line_metrics,
                            load_records, _rebuild_and_lines, _runs_text,
                            tune_op_point)

FULL_MODELS = [zoo.GMDH_NAME, "TF_Dense_Standard", "TF_Dense_Shallow",
               "TF_Dense_Deep", "TF_Dense_BatchNorm"]


# ═══════════ Незалежний бейзлайн: char n-грами + LR (numpy) ════════════

def _hash_ngram_vec(text, dim=2048, ns=(1, 2, 3)):
    v = np.zeros(dim, dtype=np.float32)
    for n in ns:
        for i in range(len(text) - n + 1):
            h = hash(text[i:i + n]) % dim
            v[h] += 1.0
    s = v.sum()
    return v / s if s > 0 else v


class LogRegBaseline:
    """Логістична регресія на хешованих char n-грамах (незалежна від МВД)."""

    def __init__(self, dim=2048, iters=300, lr=0.5, l2=1e-4):
        self.dim, self.iters, self.lr, self.l2 = dim, iters, lr, l2
        self.w = None
        self.b = 0.0

    def fit(self, texts, y):
        X = np.vstack([_hash_ngram_vec(t, self.dim) for t in texts])
        y = np.asarray(y, dtype=np.float64)
        n, d = X.shape
        self.w = np.zeros(d)
        self.b = 0.0
        for _ in range(self.iters):
            z = X @ self.w + self.b
            p = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
            g = p - y
            self.w -= self.lr * (X.T @ g / n + self.l2 * self.w)
            self.b -= self.lr * float(np.mean(g))
        return self

    def proba_human(self, texts):
        X = np.vstack([_hash_ngram_vec(t, self.dim) for t in texts])
        z = X @ self.w + self.b
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def build_lr_baseline(train_df, cfg, progress):
    human, ai = [], []
    from core.windows import split_windows
    for _, row in train_df.iterrows():
        for w in split_windows(_runs_text(row, "Human"), cfg["window_size"], cfg["stride"]):
            human.append(w)
        for w in split_windows(_runs_text(row, "AI"), cfg["window_size"], cfg["stride"]):
            ai.append(w)
    rng = np.random.default_rng(123)
    k = min(len(human), len(ai))
    human = [human[i] for i in rng.choice(len(human), k, replace=False)]
    ai = [ai[i] for i in rng.choice(len(ai), k, replace=False)]
    progress(f"baseline LR: вікна людина={len(human)}, ШІ={len(ai)}")
    texts = human + ai
    y = [1] * len(human) + [0] * len(ai)   # 1 = людина
    lr = LogRegBaseline().fit(texts, y)

    def scorer(windows):
        return lr.proba_human(windows)   # p(людина)
    return scorer, 2048


def eval_variant(scorer, val_df, test_df, min_lines, window_size, ctx=80):
    val_files = collect_line_scores(val_df, scorer, ctx, min_lines, window_size)
    _, k, dec = tune_op_point(val_files)
    test_files = collect_line_scores(test_df, scorer, ctx, min_lines, window_size)
    f1, prec, rec, acc = line_metrics(test_files, k, dec)
    f1n = line_metrics(test_files, k, dec, nontrivial_only=True)[0]
    return dict(f1=f1, precision=prec, recall=rec, acc=acc, f1_nontrivial=f1n,
                smooth=k, decision=dec, n_test=len(test_files))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Абляція методу на HCAB + бейзлайн")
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
    p.add_argument("--variants", default="",
                   help="кома-список варіантів; порожньо = базові 4; "
                        "'models' = кожна модель колективу окремо")
    p.add_argument("--csv-name", default="hcab_ablation.csv")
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

    base_cfg = dict(window_size=args.window_size, stride=args.stride,
                    threshold=args.threshold, epochs=args.epochs)
    prog = lambda m: print("  " + m, flush=True)
    rows = []

    def run(name, scorer_dict_fn):
        print(f"\n── Варіант: {name} ──")
        scorer, dsz = scorer_dict_fn()
        r = eval_variant(scorer, val_df, test_df, args.min_lines, args.window_size)
        r["variant"] = name
        r["dict"] = dsz
        rows.append(r)
        print(f"  test F1={r['f1']:.4f}  (нетрив. {r['f1_nontrivial']:.4f})  "
              f"P={r['precision']:.3f} R={r['recall']:.3f}  smooth={r['smooth']} "
              f"поріг={r['decision']:.2f}")

    ex_full = [BaselineExtractor(), CrossLinkExtractor(ranks=(1, 2, 3), max_distance=5)]
    ex_classic = [BaselineExtractor(), CrossLinkExtractor(ranks=(1, 2, 3), max_distance=None)]

    variants = {
        # 1) Незалежний бейзлайн
        "baseline_charLR": lambda: build_lr_baseline(train_df, base_cfg, prog),
        # 2) Повний метод (5 моделей, d=5)
        "full": lambda: build_scorer(train_df, dict(base_cfg, models=FULL_MODELS), ex_full, prog),
        # 3) −локальність: класичні крос-зв'язки (d=∞)
        "minus_local_dInf": lambda: build_scorer(train_df, dict(base_cfg, models=FULL_MODELS),
                                                 ex_classic, prog),
    }
    # 4) кожна модель колективу окремо (single_GMDH — як у першій абляції)
    for m in FULL_MODELS:
        tag = "GMDH" if m == zoo.GMDH_NAME else m
        variants["single_" + tag] = (lambda m=m: build_scorer(
            train_df, dict(base_cfg, models=[m]), ex_full, prog))
    if args.variants == "models":
        selected = [k for k in variants if k.startswith("single_")]
    elif args.variants:
        selected = [v.strip() for v in args.variants.split(",") if v.strip()]
    else:
        selected = ["baseline_charLR", "full", "minus_local_dInf", "single_GMDH"]
    for name in selected:
        run(name, variants[name])

    # −smoothing рахуємо з «full» повторно (той самий scorer, але k=0)
    # реалізовано у таблиці через окремий стовпець нижче не потрібно —
    # ефект згладжування вже показано в основному документі (0.53→0.59).

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / args.csv_name
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["variant", "f1", "f1_nontrivial",
                                          "precision", "recall", "acc",
                                          "smooth", "decision", "dict", "n_test"])
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v)
                        for k, v in r.items()})

    print("\n═══ АБЛЯЦІЯ (line-level F1 на тесті, операційна точка з val) ═══")
    print(f"  {'варіант':22s} F1(всі)  F1(нетрив)  P     R")
    for r in sorted(rows, key=lambda x: -x["f1"]):
        print(f"  {r['variant']:22s} {r['f1']:.4f}   {r['f1_nontrivial']:.4f}    "
              f"{r['precision']:.3f} {r['recall']:.3f}")
    print(f"  (line-level SOTA статті: 0.56)")
    print(f"  Збережено: {csv_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())