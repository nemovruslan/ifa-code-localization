"""Доповнення до hcab_neural_baseline.py на кешах того самого поділу за файлами:
  (a) гібрид: [МВД-блоки ctx|line|prev|next] ⊕ [CodeBERT-блоки] → логістична регресія;
  (b) колектив методу (5 моделей, log-odds) на CodeBERT-блоках замість МВД;
  (c) контроль: МВД-блоки → логістична регресія (той самий класифікатор, що в базисі).
Вирівнювання рядків між кешами — за (file_id, line_id). Операційна точка з val, тест один раз.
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

from hcab_ablation import FULL_MODELS
from hcab_benchmark import tune_op_point
from hcab_line_models import assemble as assemble_ifa, metrics_subset, to_files, train_collective
from hcab_neural_baseline import assemble as assemble_nb
from core.models import zoo

BLOCKS = ["ctx", "line", "prev", "next"]


def align(C_ifa, C_nb, part):
    """Індекси рядків кешу МВД у порядку рядків кешу CodeBERT (за (file, line))."""
    key_ifa = {(int(f), int(l)): i for i, (f, l) in enumerate(zip(C_ifa[f"file_{part}"], C_ifa[f"line_{part}"]))}
    idx = np.array([key_ifa[(int(f), int(l))] for f, l in zip(C_nb[f"file_{part}"], C_nb[f"line_{part}"])])
    assert np.array_equal(C_ifa[f"y_{part}"][idx], C_nb[f"y_{part}"]), part
    return idx


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--ifa", default="results_localization/cache/hcab_lines_grouped.npz")
    p.add_argument("--nb", default="results_localization/cache/hcab_codebert_grouped.npz")
    p.add_argument("--out", default="results_localization/hcab_hybrid_grouped.csv")
    p.add_argument("--seeds", default="42,43,44")
    p.add_argument("--experiments", default="hybrid_lr,codebert_collective")
    p.add_argument("--append", action="store_true", help="дописати до наявного CSV")
    p.add_argument("--epochs", type=int, default=20)
    args = p.parse_args(argv)
    prog = lambda m: print(m, flush=True)

    A0 = np.load(args.ifa, allow_pickle=True); A = {k: A0[k] for k in A0.files}
    B0 = np.load(args.nb, allow_pickle=True); B = {k: B0[k] for k in B0.files}
    ix = {part: align(A, B, part) for part in ("train", "val", "test")}
    prog("вирівняно: " + ", ".join(f"{k}={len(v)}" for k, v in ix.items()))
    gens = sorted(set(map(str, B["gen_test"])))
    y_ai = B["y_train"]

    # ОЩАДНО ДО ПАМ'ЯТІ: тримаємо лише те, що потрібно для поточного експерименту (float32),
    # кеші звільняємо одразу після збирання; раніше повний набір (МВД+CodeBERT × 3 частини) + копії
    # sklearn вичерпували ОЗП.
    meta = {k: B[k] for k in B if not k.startswith("E_")}
    def build(kind, part):
        if kind == "ifa":
            return assemble_ifa(A, part, BLOCKS)[ix[part]]
        return assemble_nb(B, part, BLOCKS)
    X = {}
    prog("розмірності: МВД %d, CodeBERT %d" % (4 * len(A["dictionary"]), 4 * B["E_train_ctx"].shape[1]))

    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    names = [zoo.GMDH_NAME if n == "GMDH" else n for n in FULL_MODELS]

    rows = []
    if args.append and Path(args.out).exists():
        rows = list(csv.DictReader(open(args.out, encoding="utf-8-sig")))
    for exp in args.experiments.split(","):
        for seed in [int(s) for s in args.seeds.split(",")]:
            rng = np.random.default_rng(seed)
            ai_idx = np.where(y_ai)[0]; hu_idx = np.where(~y_ai)[0]
            hu_idx = rng.choice(hu_idx, min(len(hu_idx), len(ai_idx)), replace=False)
            sel = np.sort(np.concatenate([ai_idx, hu_idx])); y_h = (~y_ai[sel]).astype(np.int64)
            t0 = time.time()
            kinds = {"ifa_lr": ("ifa",), "hybrid_lr": ("ifa", "nb"), "codebert_collective": ("nb",),
                     "codebert_lr": ("nb",)}[exp]
            if tuple(X.get("kinds", ())) != kinds:
                X.clear(); X["kinds"] = kinds
                for part in ("train", "val", "test"):
                    X[part] = np.concatenate([build(k, part) for k in kinds], axis=1) if len(kinds) > 1                         else build(kinds[0], part)
            Xtr = X["train"][sel]
            if exp.endswith("_lr"):
                sc = StandardScaler(copy=False).fit(Xtr)        # float32, без копій
                sc.transform(Xtr)
                clf = LogisticRegression(C=1.0, max_iter=2000, random_state=seed).fit(Xtr, y_h)
                del Xtr
                def score(Xq):
                    Xq = Xq.copy(); sc.transform(Xq); return clf.predict_proba(Xq)[:, 1]
            else:
                score = train_collective(Xtr, y_h, names, args.epochs, seed, prog); del Xtr
            train_s = time.time() - t0
            val_files = to_files(score(X["val"]), meta, "val")
            test_files = to_files(score(X["test"]), meta, "test")
            vf1, k, dec = tune_op_point([f[:3] for f in val_files])
            row = dict(experiment=exp, seed=seed, dim=X["train"].shape[1], train_rows=len(sel),
                       train_s=round(train_s, 1), val_f1=vf1, smooth=k, decision=dec)
            for subset in ("all", "trivial", "nontrivial"):
                f1, pr, rc = metrics_subset(test_files, k, dec, subset)
                row[f"test_{subset}_f1"] = f1; row[f"test_{subset}_p"] = pr; row[f"test_{subset}_r"] = rc
            for g in gens:
                for subset in ("all", "nontrivial"):
                    row[f"{g}_{subset}_f1"] = metrics_subset(test_files, k, dec, subset, g)[0]
            rows.append(row)
            prog(f"── {exp} seed {seed}: val F1={vf1:.4f} (k={k}, поріг={dec:.2f}); test усі {row['test_all_f1']:.4f} "
                 f"(P {row['test_all_p']:.3f} R {row['test_all_r']:.3f}) нетрив. {row['test_nontrivial_f1']:.4f} "
                 f"трив. {row['test_trivial_f1']:.4f}; навчання {train_s:.0f} с")
            with open(args.out, "w", newline="", encoding="utf-8-sig") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader()
                for r in rows:
                    w.writerow({kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in r.items()})
    prog(f"Збережено: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
