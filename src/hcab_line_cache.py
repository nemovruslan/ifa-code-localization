"""Кеш ознак для РЯДКОВО-ЦЕНТРОВАНОГО навчання на бенчмарку HybridCodeAuthorship.

Той самий поділ train/val/test, що в hcab_ablation.py. Для кожного рядка
будуються чотири вектори МВД-ознак над одним адаптивним словником:
  ctx    — вікно «рядок ± ctx символів» (те, що оцінюється на висновуванні);
  line   — лише сам рядок (власний стиль рядка);
  before — ctx символів перед рядком;  after — ctx символів після рядка.
Словник будується на випадковій підвибірці рядково-центрованих вікон train
(AVG, поріг T); матриці будуються потоково, порціями, щоб не тримати в
пам'яті словники підрахунків усіх рядків (інакше 230 тис. рядків × 4 блоки
вичерпують ОЗП).
Зберігається npz: X_*_{ctx,line,before,after} (float16), y, nontrivial,
generator, file_id, line_id для train/val/test.
"""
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
from core.tis import build_adaptive_dictionary
from hcab_benchmark import load_records, _rebuild_and_lines, _merge

BLOCKS = ("ctx", "line", "before", "after")


def iter_lines(df_part, ctx, min_lines, window_size, per_file_cap, rng):
    """(file_id, generator, line_idx, {block: text}, label, nontrivial)."""
    for fid, (_, row) in enumerate(df_part.iterrows()):
        text, spans, labels, nontrivial = _rebuild_and_lines(row)
        if len(labels) < min_lines or len(text) < window_size:
            continue
        if not any(labels) or all(labels):
            continue
        idxs = np.arange(len(labels))
        if per_file_cap and len(idxs) > per_file_cap:
            idxs = np.sort(rng.choice(idxs, per_file_cap, replace=False))
        for i in idxs:
            s, e = spans[i]
            win = dict(ctx=text[max(0, s - ctx):min(len(text), e + ctx)],
                       line=text[s:e],
                       before=text[max(0, s - ctx):s],
                       after=text[e:min(len(text), e + ctx)])
            yield fid, str(row["ModelId"]), int(i), win, bool(labels[i]), bool(nontrivial[i])


def build_dictionary(items, extractors, threshold, max_windows, rng, progress):
    """Словник за підвибіркою ctx-вікон train (резервуарна вибірка)."""
    sample = []
    for n, (_, _, _, win, _, _) in enumerate(items):
        if len(sample) < max_windows:
            sample.append(win["ctx"])
        else:
            j = rng.integers(0, n + 1)
            if j < max_windows:
                sample[j] = win["ctx"]
    t0 = time.time()
    counts = [_merge(w, extractors) for w in sample]
    lens = [max(1, len(w)) for w in sample]
    d = build_adaptive_dictionary(counts, lens, threshold, "AVG")
    progress(f"словник: {len(d)} ознак з {len(sample)} ctx-вікон train (T={threshold}), {time.time() - t0:.0f} с")
    return d


def featurize_stream(items, extractors, dictionary, chunk, progress, tag):
    """Потокова побудова матриць: порція рядків → 4 матриці float16 → далі."""
    t0 = time.time()
    parts = {b: [] for b in BLOCKS}
    meta = []
    buf = {b: [] for b in BLOCKS}; lens = {b: [] for b in BLOCKS}

    def flush():
        for b in BLOCKS:
            parts[b].append(build_ida(buf[b], lens[b], dictionary).astype(np.float16))
            buf[b].clear(); lens[b].clear()

    for n, (fid, gen, li, win, lab, nt) in enumerate(items):
        for b in BLOCKS:
            buf[b].append(_merge(win[b], extractors)); lens[b].append(max(1, len(win[b])))
        meta.append((fid, gen, li, lab, nt))
        if len(meta) % chunk == 0:
            flush()
            progress(f"  {tag}: {len(meta)} рядків, {time.time() - t0:.0f} с")
    if buf["ctx"]:
        flush()
    progress(f"  {tag}: разом {len(meta)} рядків, {time.time() - t0:.0f} с")
    X = {b: (np.concatenate(parts[b]) if parts[b] else np.zeros((0, len(dictionary)), np.float16))
         for b in BLOCKS}
    return X, meta


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", default="results_localization/cache/hcab_lines.npz")
    p.add_argument("--train-records", type=int, default=1500)
    p.add_argument("--val-records", type=int, default=400)
    p.add_argument("--test-records", type=int, default=500)
    p.add_argument("--window-size", type=int, default=260)
    p.add_argument("--threshold", type=float, default=0.15)
    p.add_argument("--min-lines", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--ctx", type=int, default=80)
    p.add_argument("--train-cap", type=int, default=100, help="рядків на train-файл (0 = усі)")
    p.add_argument("--extra-train", type=int, default=0,
                   help="додаткові train-записи з решти датасету (val/test незмінні)")
    p.add_argument("--dict-windows", type=int, default=40000, help="ctx-вікон train для словника")
    p.add_argument("--chunk", type=int, default=5000)
    p.add_argument("--group-by-file", action="store_true",
                   help="усі записи одного файлу (GitHubUrl) — в одному поділі (без витоку)")
    p.add_argument("--extractors", default="baseline,crosslink",
                   help="сімейства ознак: baseline,crosslink[,tokens]")
    args = p.parse_args(argv)

    print("Завантаження бенчмарку...", flush=True)
    df = load_records(Path(args.data), limit=0)
    df = df[df["AICodeTier"].isin(["Unit Test Passed", "AST Parsable"])].reset_index(drop=True)
    rng = np.random.default_rng(args.seed)
    if args.group_by_file:
        files = df["GitHubUrl"].astype(str).values
        uniq = np.array(sorted(set(files)))
        order = rng.permutation(len(uniq))
        rank = {f: r for f, r in zip(uniq[order], range(len(uniq)))}
        idx = np.array(sorted(range(len(df)), key=lambda i: rank[files[i]]))   # записи згруповано за файлом
        print(f"поділ за файлами: {len(uniq)} унікальних файлів", flush=True)
    else:
        idx = rng.permutation(len(df))
    nt, nv = args.train_records, args.val_records
    n_end = nt + nv + args.test_records
    train_idx = np.concatenate([idx[:nt], idx[n_end:n_end + args.extra_train]])
    parts = dict(train=df.iloc[train_idx], val=df.iloc[idx[nt:nt + nv]],
                 test=df.iloc[idx[nt + nv:n_end]])
    del df
    print("Записів: " + ", ".join(f"{k}={len(v)}" for k, v in parts.items()), flush=True)

    from core.features.tokens import TokenExtractor
    fam = dict(baseline=lambda: BaselineExtractor(),
               crosslink=lambda: CrossLinkExtractor(ranks=(1, 2, 3), max_distance=5),
               tokens=lambda: TokenExtractor())
    extractors = [fam[n.strip()]() for n in args.extractors.split(",") if n.strip()]
    print("екстрактори: " + ", ".join(e.name for e in extractors), flush=True)
    prog = lambda m: print(m, flush=True)

    def lines(name):
        cap = args.train_cap if name == "train" else 0
        return iter_lines(parts[name], args.ctx, args.min_lines, args.window_size, cap,
                          np.random.default_rng(args.seed + 1))

    dictionary = build_dictionary(lines("train"), extractors, args.threshold, args.dict_windows,
                                  np.random.default_rng(args.seed + 2), prog)

    arrays = dict(dictionary=np.array(dictionary, dtype=object), ctx=args.ctx,
                  threshold=args.threshold, seed=args.seed)
    for name in parts:
        X, meta = featurize_stream(lines(name), extractors, dictionary, args.chunk, prog, name)
        for b in BLOCKS:
            arrays[f"X_{name}_{b}"] = X[b]
        arrays[f"y_{name}"] = np.array([m[3] for m in meta], dtype=bool)
        arrays[f"nt_{name}"] = np.array([m[4] for m in meta], dtype=bool)
        arrays[f"file_{name}"] = np.array([m[0] for m in meta], dtype=np.int32)
        arrays[f"line_{name}"] = np.array([m[2] for m in meta], dtype=np.int32)
        arrays[f"gen_{name}"] = np.array([m[1] for m in meta], dtype=object)
        print(f"  {name}: X {X['ctx'].shape}, ШІ-рядків {int(arrays[f'y_{name}'].sum())}", flush=True)
        del X, meta

    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **arrays)
    print(f"Збережено: {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
