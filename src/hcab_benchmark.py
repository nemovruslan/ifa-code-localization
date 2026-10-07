"""Прогін методу локалізації на публічному бенчмарку HybridCodeAuthorship
(Capital One, LREC 2026) — пряме порівняння з опублікованим SOTA.

Метрика — line-level F1 (positive = AI), як у статті (їх найкращий
AIGCode Detector: line-level F1 = 0.56, chunk-level = 0.48).

Адаптація методу:
  - «свій» = людина, «чужий» = ШІ;
  - навчальні вікна: людські з HumanCode (train-записи) + ШІ з
    AI-атрибутованих рядків AICode (train-записи) → колектив бінарних
    моделей на адаптивному словнику МВД;
  - тест: для кожного AICode-файлу — посимвольна локалізація, потім
    згортка посимвольного профілю у рядкові мітки (мажоритарно) і
    порівняння з еталонною розміткою Attribution.
"""
from __future__ import annotations

import argparse
import ast
import os
import sys
from pathlib import Path

for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np

from core.features.baseline import BaselineExtractor
from core.features.crosslinks import CrossLinkExtractor
from core.ida import build_ida
from core.models.train import train_binary_scorer
from core.models import zoo
from core.segmentation import (LocalizationParams, char_profile,
                               median_smooth, overlapping_windows)
from core.tis import build_adaptive_dictionary
from core.windows import split_windows


def load_records(data_dir: Path, limit: int = 0):
    import pandas as pd
    files = sorted(str(p) for p in data_dir.glob("HybridCodeAuthorship_part_*.csv"))
    df = pd.concat((pd.read_csv(f) for f in files), ignore_index=True)
    if limit:
        df = df.sample(n=min(limit, len(df)), random_state=42).reset_index(drop=True)
    return df


def _rebuild_and_lines(row):
    """AICode-текст + межі рядків (char-offset) + мітки рядків (True=AI) +
    маска нетривіальності (True=Nontrivial), як у протоколі бенчмарку."""
    lines = [str(x) for x in ast.literal_eval(row["AICodeLines"])]
    attr = ast.literal_eval(row["Attribution"])
    triv = ast.literal_eval(row["Triviality"]) if "Triviality" in row \
        and isinstance(row["Triviality"], str) else ["Nontrivial"] * len(lines)
    text = "\n".join(lines)
    labels = [a == "AI" for a in attr]
    nontrivial = [t == "Nontrivial" for t in triv]
    spans = []
    pos = 0
    for ln in lines:
        spans.append((pos, pos + len(ln)))
        pos += len(ln) + 1   # +1 за '\n'
    return text, spans, labels, nontrivial


# ═══════════════ Спільні функції оцінювання (модульний рівень) ═════════

def collect_line_scores(df_part, scorer, ctx, min_lines, window_size):
    """Для кожного валідного запису: (line_scores p(людина), labels, nontrivial)."""
    out = []
    for _, row in df_part.iterrows():
        text, spans, labels, nontrivial = _rebuild_and_lines(row)
        if len(labels) < min_lines or len(text) < window_size:
            continue
        if not any(labels) or all(labels):
            continue
        wins = [text[max(0, s - ctx):min(len(text), e + ctx)] for (s, e) in spans]
        ls = [float(v) for v in scorer(wins)]
        out.append((ls, labels, nontrivial))
    return out


def neighbor_smooth(scores, k):
    """Згладжування оцінок сусідніх рядків (ШІ йде прогонами)."""
    if k <= 0 or len(scores) < 3:
        return list(scores)
    out = []
    for i in range(len(scores)):
        lo, hi = max(0, i - k), min(len(scores), i + k + 1)
        out.append(float(np.mean(scores[lo:hi])))
    return out


def line_metrics(files, smooth_k, decision, nontrivial_only=False):
    """Мікро-усереднені line-level P/R/F1/acc (positive = AI)."""
    TP = FP = FN = TN = 0
    for item in files:
        ls, labels = item[0], item[1]
        nontriv = item[2] if len(item) > 2 else [True] * len(labels)
        sm = neighbor_smooth(ls, smooth_k)
        for sc, tr, nt in zip(sm, labels, nontriv):
            if nontrivial_only and not nt:
                continue
            pr = sc < decision
            if tr and pr: TP += 1
            elif tr and not pr: FN += 1
            elif not tr and pr: FP += 1
            else: TN += 1
    prec = TP / (TP + FP) if TP + FP else 0.0
    rec = TP / (TP + FN) if TP + FN else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    acc = (TP + TN) / (TP + TN + FP + FN) if (TP + TN + FP + FN) else 0.0
    return f1, prec, rec, acc


def tune_op_point(val_files, ctx_ignored=None, smooth_grid=(0, 1, 2, 3),
                  dec_grid=None):
    """Найкраща (smooth_k, decision) за F1 на валідації."""
    if dec_grid is None:
        dec_grid = np.arange(0.20, 0.81, 0.02)
    best = None
    for k in smooth_grid:
        for dec in dec_grid:
            f1 = line_metrics(val_files, k, dec)[0]
            if best is None or f1 > best[0]:
                best = (f1, k, float(dec))
    return best   # (f1, smooth_k, decision)


def _runs_text(row, want):
    """Конкатенація рядків з атрибуцією want ('AI' | 'Human') з AICode.

    ВАЖЛИВО: і людські, і ШІ навчальні вікна беремо з ОДНОГО джерела
    (AICode) — так обидва класи мають однаковий розподіл форматування,
    і класифікатор вчить стиль, а не артефакт «чистий оригінал vs
    оброблений файл» (інакше на тесті всі рядки AICode здаються ШІ).
    """
    lines = [str(x) for x in ast.literal_eval(row["AICodeLines"])]
    attr = ast.literal_eval(row["Attribution"])
    return "\n".join(ln for ln, a in zip(lines, attr) if a == want)


def build_scorer(train_df, cfg, extractors, progress):
    # Пули з ТОГО САМОГО джерела (AICode): людські та ШІ рядкові прогони
    human_windows, ai_windows = [], []
    for _, row in train_df.iterrows():
        for w in split_windows(_runs_text(row, "Human"),
                               cfg["window_size"], cfg["stride"]):
            human_windows.append(w)
        for w in split_windows(_runs_text(row, "AI"),
                               cfg["window_size"], cfg["stride"]):
            ai_windows.append(w)

    # Балансування класів 1:1 — інакше колектив зміщений до більшості
    # (людських вікон у рази більше) і на тесті над-передбачає меншість
    rng0 = np.random.default_rng(123)
    k = min(len(human_windows), len(ai_windows))
    if k == 0:
        raise RuntimeError("Порожній навчальний пул (людина або ШІ)")
    if len(human_windows) > k:
        human_windows = [human_windows[i] for i in
                         rng0.choice(len(human_windows), k, replace=False)]
    if len(ai_windows) > k:
        ai_windows = [ai_windows[i] for i in
                      rng0.choice(len(ai_windows), k, replace=False)]

    progress(f"навч. вікна (збалансовано): людина={len(human_windows)}, ШІ={len(ai_windows)}")

    def counts(ws):
        return [_merge(w, extractors) for w in ws]

    all_windows = human_windows + ai_windows
    all_counts = counts(all_windows)
    lens = [max(1, len(w)) for w in all_windows]
    # свій = людина (клас 1), чужий = ШІ (клас 0)
    y = np.array([1] * len(human_windows) + [0] * len(ai_windows), dtype=np.int64)

    dictionary = build_adaptive_dictionary(all_counts, lens,
                                           cfg["threshold"], "AVG")
    progress(f"словник МВД: {len(dictionary)} ознак")
    X = build_ida(all_counts, lens, dictionary)

    # 80/20 валідація для ваг моделей
    rng = np.random.default_rng(42)
    idx = rng.permutation(len(y))
    split = int(0.8 * len(y))
    tr, val = idx[:split], idx[split:]

    scorers, weights = [], []
    for name in cfg["models"]:
        progress(f"навчання {name}...")
        try:
            s = train_binary_scorer(name, X[tr], y[tr], cfg["epochs"], 32, 42)
            pv = s.predict_proba(X[val])
            acc = float(np.mean((pv >= 0.5).astype(int) == y[val]))
            scorers.append(s)
            weights.append(max(0.01, np.log(min(0.99, max(0.01, acc)) /
                                            (1 - min(0.99, max(0.01, acc))))))
        except Exception as ex:
            progress(f"  {name} впала: {ex}")
    wsum = sum(weights) or 1.0
    weights = [w / wsum for w in weights]

    def scorer(windows):
        wc = [_merge(w, extractors) for w in windows]
        wl = [max(1, len(w)) for w in windows]
        Xw = build_ida(wc, wl, dictionary)
        acc = np.zeros(len(windows))
        for s, w in zip(scorers, weights):
            acc += w * s.predict_proba(Xw)   # p(людина)
        return acc
    return scorer, len(dictionary)


def _merge(window, extractors):
    d = {}
    for e in extractors:
        d.update(e.extract(window))
    return d


def line_labels_from_profile(profile, spans, decision=0.5):
    """Згортка посимвольного профілю у мітки рядків (True=AI).

    profile[x] = p(людина); рядок → AI, якщо середній p(людина) < decision.
    decision зсуває точку рішення (менше → менше хибних ШІ, вища precision).
    """
    preds = []
    for (s, e) in spans:
        seg = profile[s:min(e, len(profile))] if e > s else np.array([])
        preds.append(float(np.mean(seg)) < decision if len(seg) else False)
    return preds


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Бенчмарк HybridCodeAuthorship")
    p.add_argument("--data", required=True, help="Тека data/ бенчмарку")
    p.add_argument("--out", default="results_localization")
    p.add_argument("--train-records", type=int, default=1200)
    p.add_argument("--test-records", type=int, default=300)
    p.add_argument("--window-size", type=int, default=160)
    p.add_argument("--stride", type=int, default=40)
    p.add_argument("--threshold", type=float, default=0.3)
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--cross-distance", type=int, default=10)
    p.add_argument("--models", default=None)
    p.add_argument("--min-lines", type=int, default=20,
                   help="Мінімум рядків у тест-записі")
    p.add_argument("--mode", default="line", choices=["line", "profile"],
                   help="line — лінія-центрична оцінка; profile — посимвольний профіль")
    p.add_argument("--line-context", type=int, default=120,
                   help="Контекст ± символів навколо рядка (режим line)")
    p.add_argument("--val-records", type=int, default=400,
                   help="Записи валідації для підбору операційної точки")
    p.add_argument("--rigorous", action="store_true",
                   help="Строгий режим: train/val/test, гіперпараметри на val, "
                        "тест один раз (для публікації)")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)

    print("Завантаження бенчмарку (весь датасет)...")
    df = load_records(Path(args.data), limit=0)
    # Лишаємо валідні файли (проходять тести або AST-парсабельні)
    df = df[df["AICodeTier"].isin(["Unit Test Passed", "AST Parsable"])]
    df = df.reset_index(drop=True)
    print(f"Валідних записів у бенчмарку: {len(df)}")

    rng = np.random.default_rng(args.seed)
    idx = rng.permutation(len(df))
    n_val = args.val_records if args.rigorous else 0
    n_train = min(args.train_records, len(df) - args.test_records - n_val)
    if n_train < 1:
        n_train = int(len(df) * 0.6)
    train_df = df.iloc[idx[:n_train]]
    val_df = df.iloc[idx[n_train:n_train + n_val]]
    test_df = df.iloc[idx[n_train + n_val:n_train + n_val + args.test_records]]
    print(f"Записів: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")

    extractors = [BaselineExtractor()]
    extractors.append(CrossLinkExtractor(ranks=(1, 2, 3),
                                         max_distance=args.cross_distance))
    cfg = dict(window_size=args.window_size, stride=args.stride,
               threshold=args.threshold, epochs=args.epochs,
               models=[m.strip() for m in args.models.split(",")] if args.models
                      else [zoo.GMDH_NAME, "TF_Dense_Standard", "TF_Dense_Shallow"])

    scorer, dict_size = build_scorer(train_df, cfg, extractors,
                                     lambda m: print("  " + m, flush=True))

    def collect(df_part, ctx):
        return collect_line_scores(df_part, scorer, ctx, args.min_lines, args.window_size)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    dec_grid = np.arange(0.20, 0.81, 0.02)

    if args.rigorous:
        # Операційну точку (контекст, згладжування, поріг) підбираємо на VAL,
        # на TEST прогін робимо ОДИН раз — число чесне для публікації.
        ctx_grid = [80, 120, 160, 200]
        smooth_grid = [0, 1, 2, 3]
        print(f"\nПошук операційної точки на валідації ({len(val_df)} записів)...")
        best = None
        for ctx in ctx_grid:
            val_files = collect(val_df, ctx)
            for k in smooth_grid:
                for dec in dec_grid:
                    f1v = line_metrics(val_files, k, dec)[0]
                    if best is None or f1v > best[0]:
                        best = (f1v, ctx, k, float(dec))
        f1v, ctx, k, dec = best
        print(f"  Найкраще на VAL: F1={f1v:.4f}  ctx={ctx}  smooth={k}  поріг={dec:.2f}")

        test_files = collect(test_df, ctx)     # єдиний прогін на тесті
        f1, prec, rec, acc = line_metrics(test_files, k, dec)
        # Метрика і на нетривіальних рядках (протокол статті — 69% нетривіальних)
        f1n, precn, recn, accn = line_metrics(test_files, k, dec, nontrivial_only=True)
        print("\n═══ HybridCodeAuthorship — line-level (positive = AI), СТРОГО ═══")
        print(f"  Записів: train={len(train_df)}, val={len(val_df)}, test-файлів={len(test_files)}")
        print(f"  Словник МВД: {dict_size} ознак")
        print(f"  Операційна точка (з VAL): контекст={ctx}, згладж.={k}, поріг={dec:.2f}")
        print(f"  --- всі рядки ---")
        print(f"  Precision = {prec:.4f}   Recall = {rec:.4f}")
        print(f"  F1        = {f1:.4f}   Accuracy = {acc:.4f}   (line-level SOTA: 0.56)")
        print(f"  --- лише нетривіальні рядки ---")
        print(f"  Precision = {precn:.4f}   Recall = {recn:.4f}")
        print(f"  F1        = {f1n:.4f}   Accuracy = {accn:.4f}")
        (out_dir / "hcab_rigorous.txt").write_text(
            f"ALL-lines:  F1={f1:.4f} P={prec:.4f} R={rec:.4f} acc={acc:.4f}\n"
            f"NONTRIVIAL: F1={f1n:.4f} P={precn:.4f} R={recn:.4f} acc={accn:.4f}\n"
            f"val_F1={f1v:.4f} test_files={len(test_files)} dict={dict_size}\n"
            f"op_point(from VAL): context={ctx} smooth={k} decision={dec:.2f}\n"
            f"train={len(train_df)} val={len(val_df)} window={args.window_size} "
            f"stride={args.stride} T={args.threshold} d={args.cross_distance} "
            f"epochs={args.epochs} models={cfg['models']}\n", encoding="utf-8")
        return 0

    # ── нестрогий режим (швидка оцінка): dev/eval-поділ тесту ──
    file_data = collect(test_df, args.line_context)
    rng2 = np.random.default_rng(args.seed + 1)
    perm = rng2.permutation(len(file_data))
    n_dev = max(1, len(file_data) // 3)
    dev = [file_data[i] for i in perm[:n_dev]]
    ev = [file_data[i] for i in perm[n_dev:]]
    best_dec = max(dec_grid, key=lambda d: line_metrics(dev, 1, d)[0])
    f1, prec, rec, acc = line_metrics(ev, 1, best_dec)
    print("\n═══ HybridCodeAuthorship — line-level (positive = AI) ═══")
    print(f"  Тест-файлів: {len(file_data)} (dev {len(dev)} / eval {len(ev)})")
    print(f"  Словник МВД: {dict_size}; поріг (dev): {best_dec:.2f}; згладж.=1")
    print(f"  Precision = {prec:.4f}   Recall = {rec:.4f}")
    print(f"  F1        = {f1:.4f}   (line-level SOTA: 0.56)")
    print(f"  Accuracy  = {acc:.4f}")
    (out_dir / "hcab_benchmark.txt").write_text(
        f"line-level F1={f1:.4f} P={prec:.4f} R={rec:.4f} acc={acc:.4f} "
        f"eval_files={len(ev)} dict={dict_size} decision={best_dec:.2f}\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())