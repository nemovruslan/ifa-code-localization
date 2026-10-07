"""Рядково-центроване навчання колективу на кешованих ознаках
(hcab_line_cache.py). Варіанти блоків ознак:
  ctx          — лише вікно «рядок ± ctx» (як на висновуванні зараз);
  ctx+line     — + окремий блок ознак самого рядка;
  ctx+line+nb  — + блоки попереднього і наступного рядків.
Колектив і log-odds-ваги — як у build_scorer; операційна точка (k, поріг)
підбирається на val, тест — один раз на варіант.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np

from core.models import zoo
from core.models.train import train_binary_scorer
from hcab_ablation import FULL_MODELS
from hcab_benchmark import line_metrics, tune_op_point

VARIANTS = {
    "ctx": ["ctx"],
    "ctx+line": ["ctx", "line"],
    "ctx+line+nb": ["ctx", "line", "prev", "next"],
    "ctx+line+nb2": ["ctx", "line", "prev", "next", "prev2", "next2"],
    "ctx+line+nb+ba": ["ctx", "line", "prev", "next", "before", "after"],
    "all": ["ctx", "line", "prev", "next", "prev2", "next2", "before", "after"],
    # документно-контрастні блоки: відхилення від середнього по файлу
    "ctx+line+nb+rel": ["ctx", "line", "prev", "next", "rel_line", "rel_ctx"],
    "ctx+line+nb+rel+fm": ["ctx", "line", "prev", "next", "rel_line", "rel_ctx", "fmean"],
    "rel": ["rel_line", "rel_ctx"],
    "rel+nb": ["rel_line", "rel_ctx", "rel_prev", "rel_next"],
}


def neighbor_blocks(X_line, file_id, d=1):
    """Ознаки d-го попереднього/наступного рядка того самого файлу (нулі на межах)."""
    prev = np.zeros_like(X_line); nxt = np.zeros_like(X_line)
    n = len(file_id)
    same_prev = np.zeros(n, dtype=bool); same_prev[d:] = file_id[d:] == file_id[:-d]
    same_next = np.zeros(n, dtype=bool); same_next[:-d] = file_id[:-d] == file_id[d:]
    prev[same_prev] = X_line[np.where(same_prev)[0] - d]
    nxt[same_next] = X_line[np.where(same_next)[0] + d]
    return prev, nxt


def file_mean(X, file_id):
    """Середній вектор ознак по файлу (без міток) для кожного рядка."""
    Xf = X.astype(np.float32)
    out = np.empty_like(Xf)
    for f in np.unique(file_id):
        m = file_id == f
        out[m] = Xf[m].mean(axis=0)
    return out


def assemble(C, part, blocks):
    X_ctx = C[f"X_{part}_ctx"]; X_line = C[f"X_{part}_line"]
    src = dict(ctx=X_ctx, line=X_line)
    fid = C[f"file_{part}"]
    if any(b.startswith("rel") or b == "fmean" for b in blocks):
        fm_line = file_mean(X_line, fid); fm_ctx = file_mean(X_ctx, fid)
        src["fmean"] = fm_line
        src["rel_line"] = X_line.astype(np.float32) - fm_line
        src["rel_ctx"] = X_ctx.astype(np.float32) - fm_ctx
        if "rel_prev" in blocks:
            pv, nx = neighbor_blocks(src["rel_line"], fid, 1)
            src["rel_prev"], src["rel_next"] = pv, nx
    if "prev" in blocks:
        src["prev"], src["next"] = neighbor_blocks(X_line, C[f"file_{part}"], 1)
    if "prev2" in blocks:
        src["prev2"], src["next2"] = neighbor_blocks(X_line, C[f"file_{part}"], 2)
    if "before" in blocks:
        src["before"], src["after"] = C[f"X_{part}_before"], C[f"X_{part}_after"]
    return np.concatenate([src[b] for b in blocks], axis=1).astype(np.float32)


def to_files(scores, C, part):
    """Оцінки рядків → список файлів (ls, labels, nontrivial, generator) у порядку рядків."""
    fid, li = C[f"file_{part}"], C[f"line_{part}"]
    y, nt, gen = C[f"y_{part}"], C[f"nt_{part}"], C[f"gen_{part}"]
    out = []
    for f in np.unique(fid):
        m = np.where(fid == f)[0]
        m = m[np.argsort(li[m])]
        out.append((scores[m].tolist(), y[m].tolist(), nt[m].tolist(), str(gen[m][0])))
    return out


def metrics_subset(files, k, dec, subset="all", generator=None):
    sel = [f[:3] for f in files if generator is None or f[3] == generator]
    if subset == "nontrivial":
        return line_metrics(sel, k, dec, nontrivial_only=True)[:3]
    if subset == "trivial":
        flipped = [(ls, lab, [not x for x in nt]) for ls, lab, nt in sel]
        return line_metrics(flipped, k, dec, nontrivial_only=True)[:3]
    return line_metrics(sel, k, dec)[:3]


def train_collective(X, y_h, names, epochs, seed, progress):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y_h)); split = int(0.8 * len(y_h))
    tr, va = idx[:split], idx[split:]
    scorers, weights = [], []
    for name in names:
        t0 = time.time()
        s = train_binary_scorer(name, X[tr], y_h[tr], epochs, 32, seed)
        pv = s.predict_proba(X[va])
        acc = float(np.mean((pv >= 0.5).astype(int) == y_h[va]))
        a = min(0.99, max(0.01, acc))
        scorers.append(s); weights.append(max(0.01, np.log(a / (1 - a))))
        progress(f"    {name}: acc(val-80/20)={acc:.3f}, {time.time() - t0:.0f} с")
    wsum = sum(weights) or 1.0
    weights = [w / wsum for w in weights]

    def score(Xq):
        acc = np.zeros(len(Xq))
        for s, w in zip(scorers, weights):
            acc += w * s.predict_proba(Xq)
        return acc                                   # p(людина)
    return score


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--cache", default="results_localization/cache/hcab_lines.npz")
    p.add_argument("--out", default="results_localization/hcab_line_models.csv")
    p.add_argument("--variants", default="ctx,ctx+line,ctx+line+nb")
    p.add_argument("--models", default="")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--holdout-gen", default="",
                   help="leave-one-generator-out: цей генератор вилучається з train/val і є єдиним у test")
    args = p.parse_args(argv)
    names = [m.strip() for m in args.models.split(",") if m.strip()] or FULL_MODELS
    names = [zoo.GMDH_NAME if n == "GMDH" else n for n in names]

    C0 = np.load(args.cache, allow_pickle=True)
    C = {k: C0[k] for k in C0.files}
    if args.holdout_gen:
        g = args.holdout_gen
        for part in ("train", "val"):
            keep = np.array([str(x) != g for x in C[f"gen_{part}"]])
            for k in list(C):
                if k.endswith("_" + part) or (k.startswith("X_") and f"_{part}_" in k):
                    C[k] = C[k][keep]
        keep = np.array([str(x) == g for x in C["gen_test"]])
        for k in list(C):
            if k.endswith("_test") or (k.startswith("X_") and "_test_" in k):
                C[k] = C[k][keep]
        print(f"leave-one-generator-out: holdout={g}; train {len(C['y_train'])}, val {len(C['y_val'])}, test {len(C['y_test'])} рядків", flush=True)
    y_ai = C["y_train"]
    print(f"кеш: словник {len(C['dictionary'])}, train {len(y_ai)} рядків (ШІ {int(y_ai.sum())}), "
          f"val {len(C['y_val'])}, test {len(C['y_test'])}", flush=True)
    rng = np.random.default_rng(args.seed)
    ai_idx = np.where(y_ai)[0]; hu_idx = np.where(~y_ai)[0]
    hu_idx = rng.choice(hu_idx, min(len(hu_idx), len(ai_idx)), replace=False)
    sel = np.sort(np.concatenate([ai_idx, hu_idx]))
    y_h = (~y_ai[sel]).astype(np.int64)                   # 1 = людина
    print(f"збалансований train: {len(sel)} рядків", flush=True)
    gens = sorted(set(map(str, C["gen_test"])))

    rows = []
    for variant in args.variants.split(","):
        blocks = VARIANTS[variant]
        print(f"\n── {variant}: блоки {blocks}", flush=True)
        Xtr = assemble(C, "train", blocks)[sel]
        score = train_collective(Xtr, y_h, names, args.epochs, args.seed, lambda m: print(m, flush=True))
        del Xtr
        val_files = to_files(score(assemble(C, "val", blocks)), C, "val")
        test_files = to_files(score(assemble(C, "test", blocks)), C, "test")
        vf1, k, dec = tune_op_point([f[:3] for f in val_files])
        row = dict(variant=variant, dim=len(blocks) * len(C["dictionary"]), val_f1=vf1, smooth=k, decision=dec)
        for subset in ("all", "trivial", "nontrivial"):
            f1, pr, rc = metrics_subset(test_files, k, dec, subset)
            row[f"test_{subset}_f1"] = f1; row[f"test_{subset}_p"] = pr; row[f"test_{subset}_r"] = rc
        for g in gens:
            for subset in ("all", "nontrivial"):
                row[f"{g}_{subset}_f1"] = metrics_subset(test_files, k, dec, subset, g)[0]
        rows.append(row)
        print(f"   val F1={vf1:.4f} (k={k}, поріг={dec:.2f})", flush=True)
        print(f"   test  усі {row['test_all_f1']:.4f} (P {row['test_all_p']:.3f} R {row['test_all_r']:.3f})"
              f"   нетрив. {row['test_nontrivial_f1']:.4f}   трив. {row['test_trivial_f1']:.4f}", flush=True)
        print("   по генераторах (усі / нетрив.): " + "  ".join(
            f"{g}: {row[f'{g}_all_f1']:.3f}/{row[f'{g}_nontrivial_f1']:.3f}" for g in gens), flush=True)

    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader()
        for r in rows:
            w.writerow({kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in r.items()})
    print(f"\nЗбережено: {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
