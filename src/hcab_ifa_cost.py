"""Замір вартості МВД-конвеєра на тестових рядках поділу за файлами: побудова блоків
[ctx|line|prev|next] (ознаки + матриця МВД над словником кешу) і оцінювання колективом.
Для порівняння з CodeBERT (≈ 60 мс/рядок на тому ж CPU)."""
from __future__ import annotations

import argparse
import sys
import time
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
from hcab_ablation import FULL_MODELS
from hcab_benchmark import _merge, load_records
from hcab_line_cache import iter_lines
from hcab_line_models import assemble, neighbor_blocks
from hcab_neural_baseline import split_records
from core.models import zoo


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="../data/c1-hybrid-code-authorship/data")
    p.add_argument("--cache", default="results_localization/cache/hcab_lines_grouped.npz")
    p.add_argument("--records", type=int, default=60, help="тестових записів для заміру")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--tokens", action="store_true", help="словник із токенними ознаками (кеш *_tok)")
    p.add_argument("--gbdt", action="store_true", help="додатково заміряти бустинг (LightGBM) на тих самих блоках")
    args = p.parse_args(argv)
    C0 = np.load(args.cache, allow_pickle=True); C = {k: C0[k] for k in C0.files}
    dictionary = list(C["dictionary"]); ctx = int(C["ctx"])
    print(f"словник {len(dictionary)}, ctx {ctx}", flush=True)

    # 1) навчання колективу на кешованих блоках (один раз; вимірюємо час)
    y_ai = C["y_train"]; rng = np.random.default_rng(42)
    ai = np.where(y_ai)[0]; hu = rng.choice(np.where(~y_ai)[0], len(ai), replace=False)
    sel = np.sort(np.concatenate([ai, hu])); y_h = (~y_ai[sel]).astype(np.int64)
    Xtr = assemble(C, "train", ["ctx", "line", "prev", "next"])[sel]
    names = [zoo.GMDH_NAME if n == "GMDH" else n for n in FULL_MODELS]
    t0 = time.time(); scorers = [train_binary_scorer(n, Xtr, y_h, args.epochs, 32, 42) for n in names]
    train_s = time.time() - t0
    print(f"навчання колективу ({len(sel)} рядків × {Xtr.shape[1]}): {train_s:.0f} с", flush=True)
    bst = None
    if args.gbdt:
        import lightgbm as lgb
        t0 = time.time()
        bst = lgb.train(dict(objective="binary", learning_rate=0.05, num_leaves=63, feature_fraction=0.5,
                             bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, min_data_in_leaf=50,
                             num_threads=4, verbose=-1, seed=42),
                        lgb.Dataset(Xtr, label=y_h), num_boost_round=1500)
        print(f"навчання бустингу (1500 дерев): {time.time() - t0:.0f} с", flush=True)

    # 2) висновування на сирих тестових рядках: ознаки → МВД → блоки → колектив
    df = load_records(Path(args.data), limit=0)
    df = df[df["AICodeTier"].isin(["Unit Test Passed", "AST Parsable"])].reset_index(drop=True)
    parts = split_records(df, 42, 1500, 400, 500, True); del df, Xtr
    test = parts["test"].iloc[:args.records]
    extractors = [BaselineExtractor(), CrossLinkExtractor(ranks=(1, 2, 3), max_distance=5)]
    if args.tokens:
        from core.features.tokens import TokenExtractor
        extractors.append(TokenExtractor())

    items = list(iter_lines(test, ctx, 20, 260, 0, np.random.default_rng(43)))
    n = len(items)
    t0 = time.time()
    counts = {b: [_merge(it[3][b], extractors) for it in items] for b in ("ctx", "line")}
    lens = {b: [max(1, len(it[3][b])) for it in items] for b in ("ctx", "line")}
    feat_s = time.time() - t0
    t0 = time.time()
    X_ctx = build_ida(counts["ctx"], lens["ctx"], dictionary).astype(np.float32)
    X_line = build_ida(counts["line"], lens["line"], dictionary).astype(np.float32)
    fid = np.array([it[0] for it in items])
    prev, nxt = neighbor_blocks(X_line, fid, 1)
    X = np.concatenate([X_ctx, X_line, prev, nxt], axis=1)
    ida_s = time.time() - t0
    t0 = time.time()
    for s_ in scorers:
        s_.predict_proba(X)
    pred_s = time.time() - t0
    gb_s = 0.0
    if bst is not None:
        t0 = time.time(); bst.predict(X); gb_s = time.time() - t0
        print(f"  бустинг: {gb_s:.1f} с ({1000*gb_s/n:.3f} мс/рядок)", flush=True)
    tot = feat_s + ida_s + pred_s
    print(f"тест: {n} рядків із {len(test)} записів", flush=True)
    print(f"  ознаки: {feat_s:.1f} с ({1000*feat_s/n:.2f} мс/рядок); МВД-матриця: {ida_s:.1f} с "
          f"({1000*ida_s/n:.2f} мс/рядок); колектив: {pred_s:.1f} с ({1000*pred_s/n:.3f} мс/рядок)", flush=True)
    print(f"  разом {tot:.1f} с = {1000*tot/n:.2f} мс/рядок; CodeBERT ≈ 60 мс/рядок → ×{60/(1000*tot/n):.0f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
