"""Нейронний базис на ТОМУ САМОМУ поділі бенчмарку HybridCodeAuthorship
(за файлами, --group-by-file, як у hcab_line_cache.py): попередньо навчена
кодова модель (CodeBERT, mean-pooling останнього шару) + логістична регресія.

Об'єкт — той самий, що в блоковому МВД: рядок із блоками
  [ emb(ctx) | emb(line) | emb(line(ℓ−1)) | emb(line(ℓ+1)) ],
де ctx — вікно «рядок ± ctx символів». Класи балансуються підвибіркою (як у
train_collective), операційна точка (згладжування k, поріг) — з val, тест —
один раз. Ембединги кешуються в npz, тож зерна (підвибірка train) — дешеві.

Запуск (повний, ≈ 1–2 год на CPU):
  python-runtime\\python.exe authorship_experiment\\hcab_neural_baseline.py --data <dir>
Швидка перевірка конвеєра: --smoke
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

from hcab_benchmark import load_records, tune_op_point
from hcab_line_cache import iter_lines
from hcab_line_models import metrics_subset, neighbor_blocks, to_files

VARIANTS = {
    "ctx": ["ctx"],
    "ctx+line": ["ctx", "line"],
    "ctx+line+nb": ["ctx", "line", "prev", "next"],
}


def split_records(df, seed, n_train, n_val, n_test, group_by_file):
    """Той самий поділ, що в hcab_line_cache.py (seed 42 → ідентичні записи)."""
    rng = np.random.default_rng(seed)
    if group_by_file:
        files = df["GitHubUrl"].astype(str).values
        uniq = np.array(sorted(set(files)))
        order = rng.permutation(len(uniq))
        rank = {f: r for f, r in zip(uniq[order], range(len(uniq)))}
        idx = np.array(sorted(range(len(df)), key=lambda i: rank[files[i]]))
    else:
        idx = rng.permutation(len(df))
    n_end = n_train + n_val + n_test
    return dict(train=df.iloc[idx[:n_train]], val=df.iloc[idx[n_train:n_train + n_val]],
                test=df.iloc[idx[n_train + n_val:n_end]])


def load_encoder(name):
    import torch
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModel.from_pretrained(name)
    model.eval()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    return tok, model


def embed_texts(texts, tok, model, batch, max_len, progress, tag):
    """Mean-pooling останнього шару; дублікати текстів рахуються один раз."""
    import torch
    uniq = {}
    order = []
    for t in texts:
        if t not in uniq:
            uniq[t] = len(uniq)
        order.append(uniq[t])
    keys = list(uniq.keys())
    dim = model.config.hidden_size
    E = np.zeros((len(keys), dim), dtype=np.float16)
    by_len = np.argsort([len(k) for k in keys])          # батчі близької довжини → менше паддінгу
    t0 = time.time()
    with torch.no_grad():
        for bi, s in enumerate(range(0, len(keys), batch)):
            ids = by_len[s:s + batch]
            chunk = [keys[i] for i in ids]
            enc = tok(chunk, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
            out = model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).to(out.dtype)
            pooled = (out * mask).sum(1) / mask.sum(1).clamp(min=1.0)
            E[ids] = pooled.numpy().astype(np.float16)
            if bi % 100 == 0:
                progress(f"  {tag}: {s + len(chunk)}/{len(keys)} унікальних текстів "
                         f"(з {len(texts)}), {time.time() - t0:.0f} с")
    progress(f"  {tag}: разом {len(keys)} унікальних / {len(texts)} текстів, {time.time() - t0:.0f} с")
    return E[np.array(order)]


def build_cache(args, progress):
    import torch  # noqa: F401  (перевірка, що встановлено)
    progress("Завантаження бенчмарку...")
    df = load_records(Path(args.data), limit=0)
    df = df[df["AICodeTier"].isin(["Unit Test Passed", "AST Parsable"])].reset_index(drop=True)
    parts = split_records(df, args.seed, args.train_records, args.val_records, args.test_records,
                          not args.no_group)
    del df
    progress("Записів: " + ", ".join(f"{k}={len(v)}" for k, v in parts.items()))
    tok, model = load_encoder(args.model)
    progress(f"Модель {args.model}: hidden {model.config.hidden_size}")
    arrays = dict(model=args.model, ctx=args.ctx, seed=args.seed)
    for name in parts:
        cap = args.train_cap if name == "train" else 0
        items = list(iter_lines(parts[name], args.ctx, args.min_lines, args.window_size, cap,
                                np.random.default_rng(args.seed + 1)))
        if name == "train" and args.human_pool > 0:
            # ембедимо лише пул: усі ШІ-рядки + human_pool × стільки ж людських (зерно поділу)
            y = np.array([it[4] for it in items]); ai = np.where(y)[0]; hu = np.where(~y)[0]
            rng = np.random.default_rng(args.seed + 3)
            hu = rng.choice(hu, min(len(hu), int(args.human_pool * len(ai))), replace=False)
            keep = np.sort(np.concatenate([ai, hu])); items = [items[i] for i in keep]
            progress(f"train: пул {len(items)} рядків (ШІ {len(ai)}, людина {len(hu)}) з усіх рядків")
        progress(f"{name}: {len(items)} рядків")
        texts_ctx = [it[3]["ctx"] for it in items]
        texts_line = [it[3]["line"] if it[3]["line"].strip() else "<empty>" for it in items]
        arrays[f"E_{name}_ctx"] = embed_texts(texts_ctx, tok, model, args.batch, args.max_len, progress, f"{name}/ctx")
        arrays[f"E_{name}_line"] = embed_texts(texts_line, tok, model, args.batch, args.max_len, progress, f"{name}/line")
        arrays[f"y_{name}"] = np.array([it[4] for it in items], dtype=bool)
        arrays[f"nt_{name}"] = np.array([it[5] for it in items], dtype=bool)
        arrays[f"file_{name}"] = np.array([it[0] for it in items], dtype=np.int32)
        arrays[f"line_{name}"] = np.array([it[2] for it in items], dtype=np.int32)
        arrays[f"gen_{name}"] = np.array([it[1] for it in items], dtype=object)
        del items, texts_ctx, texts_line
    if not args.smoke:
        out = Path(args.cache); out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, **arrays)
        progress(f"Кеш збережено: {out}")
    return arrays


def assemble(C, part, blocks):
    src = dict(ctx=C[f"E_{part}_ctx"], line=C[f"E_{part}_line"])
    if "prev" in blocks:
        src["prev"], src["next"] = neighbor_blocks(src["line"], C[f"file_{part}"], 1)
    return np.concatenate([src[b] for b in blocks], axis=1).astype(np.float32)


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="../data/c1-hybrid-code-authorship/data")
    p.add_argument("--cache", default="results_localization/cache/hcab_codebert_grouped.npz")
    p.add_argument("--out", default="results_localization/hcab_neural_baseline_grouped.csv")
    p.add_argument("--model", default="microsoft/codebert-base")
    p.add_argument("--train-records", type=int, default=1500)
    p.add_argument("--val-records", type=int, default=400)
    p.add_argument("--test-records", type=int, default=500)
    p.add_argument("--window-size", type=int, default=260)
    p.add_argument("--min-lines", type=int, default=20)
    p.add_argument("--ctx", type=int, default=80)
    p.add_argument("--train-cap", type=int, default=0, help="рядків на train-файл (0 = усі)")
    p.add_argument("--seed", type=int, default=42, help="зерно ПОДІЛУ (як у кеші МВД)")
    p.add_argument("--seeds", default="42,43,44", help="зерна підвибірки train для LR")
    p.add_argument("--variants", default="ctx,ctx+line+nb")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--max-len", type=int, default=96)
    p.add_argument("--human-pool", type=float, default=1.5,
                   help="train: людських рядків у пулі = коеф. × ШІ-рядків (0 = усі)")
    p.add_argument("--C", type=float, default=1.0)
    p.add_argument("--no-group", action="store_true", help="поділ за записами (з витоком)")
    p.add_argument("--smoke", action="store_true", help="крихітний прогін для перевірки конвеєра")
    args = p.parse_args(argv)
    if args.smoke:
        args.train_records, args.val_records, args.test_records = 12, 4, 4
        args.train_cap = 30
        args.out = args.out.replace(".csv", "_smoke.csv")
    prog = lambda m: print(m, flush=True)

    cache = Path(args.cache)
    if cache.exists() and not args.smoke:
        C0 = np.load(cache, allow_pickle=True)
        C = {k: C0[k] for k in C0.files}
        prog(f"кеш: {cache} (модель {C['model']})")
    else:
        C = build_cache(args, prog)

    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    y_ai = C["y_train"]
    gens = sorted(set(map(str, C["gen_test"])))
    prog(f"train {len(y_ai)} рядків (ШІ {int(y_ai.sum())}), val {len(C['y_val'])}, test {len(C['y_test'])}")
    rows = []
    for variant in args.variants.split(","):
        blocks = VARIANTS[variant]
        Xtr_all = assemble(C, "train", blocks)
        Xva = assemble(C, "val", blocks); Xte = assemble(C, "test", blocks)
        for seed in [int(s) for s in args.seeds.split(",")]:
            rng = np.random.default_rng(seed)
            ai_idx = np.where(y_ai)[0]; hu_idx = np.where(~y_ai)[0]
            hu_idx = rng.choice(hu_idx, min(len(hu_idx), len(ai_idx)), replace=False)
            sel = np.sort(np.concatenate([ai_idx, hu_idx]))
            y_h = (~y_ai[sel]).astype(np.int64)            # 1 = людина
            t0 = time.time()
            sc = StandardScaler().fit(Xtr_all[sel])
            clf = LogisticRegression(C=args.C, max_iter=2000, random_state=seed)
            clf.fit(sc.transform(Xtr_all[sel]), y_h)
            train_s = time.time() - t0
            score = lambda X: clf.predict_proba(sc.transform(X))[:, 1]   # p(людина)
            val_files = to_files(score(Xva), C, "val")
            test_files = to_files(score(Xte), C, "test")
            vf1, k, dec = tune_op_point([f[:3] for f in val_files])
            row = dict(variant=variant, seed=seed, dim=Xtr_all.shape[1], train_rows=len(sel),
                       train_s=round(train_s, 1), val_f1=vf1, smooth=k, decision=dec)
            for subset in ("all", "trivial", "nontrivial"):
                f1, pr, rc = metrics_subset(test_files, k, dec, subset)
                row[f"test_{subset}_f1"] = f1; row[f"test_{subset}_p"] = pr; row[f"test_{subset}_r"] = rc
            for g in gens:
                for subset in ("all", "nontrivial"):
                    row[f"{g}_{subset}_f1"] = metrics_subset(test_files, k, dec, subset, g)[0]
            rows.append(row)
            prog(f"── {variant} seed {seed}: val F1={vf1:.4f} (k={k}, поріг={dec:.2f}); "
                 f"test усі {row['test_all_f1']:.4f} (P {row['test_all_p']:.3f} R {row['test_all_r']:.3f}) "
                 f"нетрив. {row['test_nontrivial_f1']:.4f} трив. {row['test_trivial_f1']:.4f}; LR {train_s:.0f} с")
            prog("   по генераторах (усі / нетрив.): " + "  ".join(
                f"{g}: {row[f'{g}_all_f1']:.3f}/{row[f'{g}_nontrivial_f1']:.3f}" for g in gens))
        del Xtr_all, Xva, Xte

    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader()
        for r in rows:
            w.writerow({kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in r.items()})
    prog(f"Збережено: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
