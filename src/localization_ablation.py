"""Абляційні дослідження методу локалізації: сітка d (K(k,d)),
криві навчання, порівняння режимів злиття шарів під атаками.

Кожен рядок результату — середнє по фіксованому наборі пар × seed.
Результати одразу пишуться у CSV (checkpoint), прогін продовжується.

Приклади:
    python localization_ablation.py --data ..\\texts --study distance
    python localization_ablation.py --data ..\\texts --study learning-curve
    python localization_ablation.py --data ..\\texts --study fusion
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

from core.dataset import load_dataset
from core.experiment import setup_logging
from core.localization_experiment import (LocalizationExpConfig,
                                          run_localization_experiment)

# Фіксований набір пар для абляцій (репрезентативний: сильні й слабкі)
ABLATION_PAIRS = [
    ("DmytroSemenov", "ChatGPT"),
    ("MaxKotliar", "ClaudeCode"),
    ("JoshuaBloch", "ChatGPT"),
    ("PaulMiller", "ClaudeCode"),
]


def eval_setting(authors_by_name, pairs, seeds, base_kwargs,
                 attack=None, progress_tag=""):
    """Середні метрики + словник по набору пар × seed для однієї конфігурації."""
    char_f1, seg_f1, mae, dict_sizes = [], [], [], []
    for own, foreign in pairs:
        if own not in authors_by_name or foreign not in authors_by_name:
            continue
        for seed in seeds:
            cfg = LocalizationExpConfig(seed=seed, **base_kwargs)
            try:
                rows, agg, scorer = run_localization_experiment(
                    authors_by_name[own].files, authors_by_name[foreign].files,
                    cfg, progress=None, attack_layer=attack)
            except Exception as ex:
                print(f"    [{progress_tag}] {own}<-{foreign} s{seed}: {ex}")
                continue
            if agg:
                char_f1.append(agg["char_f1"])
                seg_f1.append(agg["segment_f1"])
                mae.append(agg["boundary_mae"])
                dict_sizes.append(sum(len(ls.dictionary)
                                      for ls in scorer.layer_scorers))
    finite = lambda xs: [x for x in xs if np.isfinite(x)]
    return {
        "char_f1": float(np.mean(finite(char_f1))) if finite(char_f1) else float("nan"),
        "char_f1_std": float(np.std(finite(char_f1))) if finite(char_f1) else float("nan"),
        "segment_f1": float(np.mean(finite(seg_f1))) if finite(seg_f1) else float("nan"),
        "boundary_mae": float(np.mean(finite(mae))) if finite(mae) else float("nan"),
        "dict_size": float(np.mean(dict_sizes)) if dict_sizes else float("nan"),
        "n": len(char_f1),
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Абляції методу локалізації")
    p.add_argument("--data", required=True)
    p.add_argument("--study", required=True,
                   choices=["distance", "learning-curve", "fusion"])
    p.add_argument("--out", default="results_localization")
    p.add_argument("--seeds", default="42,43,44")
    p.add_argument("--epochs", type=int, default=25)
    args = p.parse_args(argv)

    out_dir = Path(args.out)
    setup_logging(out_dir)
    authors = load_dataset(Path(args.data))
    by_name = {a.name: a for a in authors}
    seeds = [int(s) for s in args.seeds.split(",")]
    pairs = [(o, f) for o, f in ABLATION_PAIRS if o in by_name and f in by_name]

    common = dict(window_size=300, stride=75, tis_threshold=0.5,
                  min_segment=150, epochs=args.epochs, n_mixtures=6,
                  n_inserts=2, insert_min=400, insert_max=1200)

    csv_path = out_dir / f"ablation_{args.study}.csv"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Дослідження: {args.study}   пар: {len(pairs)}   seeds: {seeds}")

    rows = []
    if args.study == "distance":
        # K(k, d): класичні (всі пари) vs дистанційно-обмежені
        settings = [("all", None), ("d1", 1), ("d3", 3),
                    ("d5", 5), ("d10", 10), ("d20", 20)]
        header = ["setting", "d", "char_f1", "char_f1_std", "segment_f1",
                  "boundary_mae", "dict_size", "n"]
        for name, d in settings:
            print(f"  d={name}...", flush=True)
            m = eval_setting(by_name, pairs, seeds,
                             dict(common, crosslink_max_distance=d),
                             progress_tag=name)
            m.update({"setting": name, "d": d if d is not None else "∞"})
            rows.append(m)
            print(f"    char-F1={m['char_f1']:.3f}  |D|={m['dict_size']:.0f}  "
                  f"seg-F1={m['segment_f1']:.3f}")

    elif args.study == "learning-curve":
        header = ["fraction", "char_f1", "char_f1_std", "segment_f1",
                  "boundary_mae", "dict_size", "n"]
        for frac in [0.2, 0.4, 0.6, 0.8, 1.0]:
            print(f"  train_fraction={frac}...", flush=True)
            m = eval_setting(by_name, pairs, seeds,
                             dict(common, train_fraction=frac),
                             progress_tag=f"f{frac}")
            m["fraction"] = frac
            rows.append(m)
            print(f"    char-F1={m['char_f1']:.3f} ± {m['char_f1_std']:.3f}  "
                  f"seg-F1={m['segment_f1']:.3f}")

    else:  # fusion
        header = ["fusion", "attack", "char_f1", "char_f1_std", "segment_f1",
                  "boundary_mae", "dict_size", "n"]
        for fusion in ["logodds", "uniform", "min"]:
            for attack in [None, "L2"]:
                tag = f"{fusion}/{attack or 'clean'}"
                print(f"  {tag}...", flush=True)
                m = eval_setting(by_name, pairs, seeds,
                                 dict(common, layers=["L0", "L1", "L2", "L3"],
                                      fusion=fusion),
                                 attack=attack, progress_tag=tag)
                m.update({"fusion": fusion, "attack": attack or "clean"})
                rows.append(m)
                print(f"    char-F1={m['char_f1']:.3f}  seg-F1={m['segment_f1']:.3f}")

    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(r[k], 4) if isinstance(r.get(k), float) else r.get(k))
                        for k in header})
    print(f"\nЗбережено: {csv_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())