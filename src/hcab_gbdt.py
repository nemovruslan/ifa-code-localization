"""Нелінійний оцінювач на блокових МВД-ознаках (пункт 2 удосконалення): LightGBM
замість колективу/логістичної регресії, той самий кеш, та сама балансування,
операційна точка з val, тест один раз. Внутрішній 80/20 поділ train — для ранньої
зупинки (як у train_collective)."""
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

from hcab_benchmark import tune_op_point
from hcab_line_models import VARIANTS, assemble, metrics_subset, to_files
from hcab_ablation import FULL_MODELS
from core.models import zoo
from core.models.train import train_binary_scorer


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--cache", default="results_localization/cache/hcab_lines_grouped.npz")
    p.add_argument("--out", default="results_localization/hcab_gbdt_grouped.csv")
    p.add_argument("--variants", default="ctx+line+nb")
    p.add_argument("--seeds", default="42,43,44")
    p.add_argument("--leaves", type=int, default=63)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--rounds", type=int, default=1500)
    p.add_argument("--append", action="store_true")
    p.add_argument("--ensemble", action="store_true",
                   help="колектив: 5 моделей методу + бустинг як шостий член, log-odds-ваги за val-80/20")
    args = p.parse_args(argv)
    prog = lambda m: print(m, flush=True)
    import lightgbm as lgb

    C0 = np.load(args.cache, allow_pickle=True); C = {k: C0[k] for k in C0.files}
    y_ai = C["y_train"]; gens = sorted(set(map(str, C["gen_test"])))
    prog(f"кеш {args.cache}: словник {len(C['dictionary'])}, train {len(y_ai)}, val {len(C['y_val'])}, test {len(C['y_test'])}")
    rows = []
    if args.append and Path(args.out).exists():
        rows = list(csv.DictReader(open(args.out, encoding="utf-8-sig")))
    for variant in args.variants.split(","):
        blocks = VARIANTS[variant]
        Xtr_all = assemble(C, "train", blocks); Xva = assemble(C, "val", blocks); Xte = assemble(C, "test", blocks)
        for seed in [int(s) for s in args.seeds.split(",")]:
            rng = np.random.default_rng(seed)
            ai = np.where(y_ai)[0]; hu = rng.choice(np.where(~y_ai)[0], len(ai), replace=False)
            sel = np.sort(np.concatenate([ai, hu])); y_h = (~y_ai[sel]).astype(np.int64)
            idx = rng.permutation(len(sel)); split = int(0.8 * len(sel))
            tr, va = sel[idx[:split]], sel[idx[split:]]
            t0 = time.time()
            dtr = lgb.Dataset(Xtr_all[tr], label=y_h[idx[:split]])
            dva = lgb.Dataset(Xtr_all[va], label=y_h[idx[split:]], reference=dtr)
            params = dict(objective="binary", learning_rate=args.lr, num_leaves=args.leaves,
                          feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
                          min_data_in_leaf=50, num_threads=4, verbose=-1, seed=seed)
            bst = lgb.train(params, dtr, num_boost_round=args.rounds, valid_sets=[dva],
                            callbacks=[lgb.early_stopping(100, verbose=False)])
            score = lambda X: bst.predict(X, num_iteration=bst.best_iteration)   # p(людина)
            if args.ensemble:
                # шість членів: 5 моделей методу + бустинг; ваги log-odds за точністю на val-80/20
                names = [zoo.GMDH_NAME if n == "GMDH" else n for n in FULL_MODELS]
                members, weights = [], []
                for name in names:
                    m = train_binary_scorer(name, Xtr_all[tr], y_h[idx[:split]], 20, 32, seed)
                    acc = float(np.mean((m.predict_proba(Xtr_all[va]) >= 0.5).astype(int) == y_h[idx[split:]]))
                    a = min(0.99, max(0.01, acc)); members.append(m.predict_proba); weights.append(max(0.01, np.log(a / (1 - a))))
                    prog(f"    {name}: acc(val-80/20)={acc:.3f}")
                acc = float(np.mean((score(Xtr_all[va]) >= 0.5).astype(int) == y_h[idx[split:]]))
                a = min(0.99, max(0.01, acc)); members.append(score); weights.append(max(0.01, np.log(a / (1 - a))))
                prog(f"    LightGBM: acc(val-80/20)={acc:.3f}; ваги {np.round(np.array(weights) / sum(weights), 3).tolist()}")
                wsum = sum(weights); weights = [w / wsum for w in weights]
                def score(X, _m=members, _w=weights):
                    return sum(w * f(X) for f, w in zip(_m, _w))
            train_s = time.time() - t0
            val_files = to_files(score(Xva), C, "val"); test_files = to_files(score(Xte), C, "test")
            vf1, k, dec = tune_op_point([f[:3] for f in val_files])
            row = dict(experiment=("collective+gbdt:" if args.ensemble else "gbdt:") + variant, seed=seed, dim=Xtr_all.shape[1], train_rows=len(sel),
                       best_iter=bst.best_iteration, train_s=round(train_s, 1), val_f1=vf1, smooth=k, decision=dec)
            for subset in ("all", "trivial", "nontrivial"):
                f1, pr, rc = metrics_subset(test_files, k, dec, subset)
                row[f"test_{subset}_f1"] = f1; row[f"test_{subset}_p"] = pr; row[f"test_{subset}_r"] = rc
            for g in gens:
                for subset in ("all", "nontrivial"):
                    row[f"{g}_{subset}_f1"] = metrics_subset(test_files, k, dec, subset, g)[0]
            rows.append(row)
            prog(f"── {'collective+gbdt' if args.ensemble else 'gbdt'} {variant} seed {seed}: {bst.best_iteration} ітер., val F1={vf1:.4f} (k={k}, поріг={dec:.2f}); "
                 f"test усі {row['test_all_f1']:.4f} (P {row['test_all_p']:.3f} R {row['test_all_r']:.3f}) "
                 f"нетрив. {row['test_nontrivial_f1']:.4f} трив. {row['test_trivial_f1']:.4f}; {train_s:.0f} с")
            with open(args.out, "w", newline="", encoding="utf-8-sig") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader()
                for r in rows:
                    w.writerow({kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in r.items()})
        del Xtr_all, Xva, Xte
    prog(f"Збережено: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
