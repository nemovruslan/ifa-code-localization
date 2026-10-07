"""Пакетні експерименти локалізації: багато пар авторів × повтори.

Результат кожної пари×seed зберігається одразу (checkpoint у CSV) —
перерваний прогін продовжується з місця зупинки.

Приклади:
    # Всі пари «людина ↔ ШІ» (база = людина, донор = ШІ), 3 повтори
    python localization_batch.py --data ..\\texts --auto human-ai --repeats 3

    # Конкретні пари
    python localization_batch.py --data ..\\texts --pairs "JoshuaBloch:ChatGPT,PaulMiller:ClaudeCode"

    # Людина ↔ людина (складніші випадки)
    python localization_batch.py --data ..\\texts --auto human-human --repeats 3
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

FIELDS = ["own", "foreign", "seed", "layers", "attack", "fusion",
          "char_f1", "char_precision", "char_recall",
          "segment_f1", "boundary_mae", "n_mixtures"]


def load_done(csv_path: Path) -> set:
    done = set()
    if csv_path.exists():
        with open(csv_path, encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                done.add((row["own"], row["foreign"], row["seed"],
                          row["layers"], row["attack"], row["fusion"]))
    return done


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Пакетні експерименти локалізації")
    p.add_argument("--data", required=True)
    p.add_argument("--out", default="results_localization")
    p.add_argument("--pairs", default=None,
                   help="Пари 'A:B,A:C' (A — база/«свій», B — донор)")
    p.add_argument("--auto", default=None,
                   choices=["human-ai", "human-human", "ai-human"],
                   help="Автогенерація пар з корпусу")
    p.add_argument("--limit", type=int, default=0,
                   help="Обмежити кількість пар (0 = всі)")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--layers", default="L0")
    p.add_argument("--attack", default="", choices=["", "L1", "L2", "L3"])
    p.add_argument("--fusion", default="logodds",
                   choices=["logodds", "uniform", "min"])
    p.add_argument("--models", default=None)
    p.add_argument("--window-size", type=int, default=300)
    p.add_argument("--stride", type=int, default=75)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--min-segment", type=int, default=150)
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--mixtures", type=int, default=6)
    p.add_argument("--inserts", type=int, default=2)
    p.add_argument("--insert-min", type=int, default=400)
    p.add_argument("--insert-max", type=int, default=1200)
    p.add_argument("--cross-distance", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)

    out_dir = Path(args.out)
    setup_logging(out_dir)
    authors = load_dataset(Path(args.data))
    by_name = {a.name: a for a in authors}

    pairs = []
    if args.pairs:
        for token in args.pairs.split(","):
            a, b = token.strip().split(":")
            pairs.append((a.strip(), b.strip()))
    elif args.auto:
        humans = [a.name for a in authors if a.kind == "human"]
        ais = [a.name for a in authors if a.kind == "ai"]
        if args.auto == "human-ai":
            pairs = [(h, ai) for h in humans for ai in ais]
        elif args.auto == "ai-human":
            pairs = [(ai, h) for ai in ais for h in humans]
        else:
            pairs = [(h1, h2) for h1 in humans for h2 in humans if h1 != h2]
    else:
        print("Задайте --pairs або --auto")
        return 1
    if args.limit > 0:
        pairs = pairs[:args.limit]

    csv_path = out_dir / "localization_batch.csv"
    done = load_done(csv_path)
    write_header = not csv_path.exists()
    out_dir.mkdir(parents=True, exist_ok=True)

    layers = [s.strip() for s in args.layers.split(",") if s.strip()]
    total_runs = len(pairs) * args.repeats
    run_no = 0
    print(f"Пар: {len(pairs)}, повторів: {args.repeats} → прогонів: {total_runs} "
          f"(готово раніше: {len(done)})")

    with open(csv_path, "a", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if write_header:
            writer.writeheader()

        for own_name, foreign_name in pairs:
            if own_name not in by_name or foreign_name not in by_name:
                print(f"  [пропуск] невідома пара {own_name}:{foreign_name}")
                continue
            for r in range(args.repeats):
                run_no += 1
                seed = args.seed + r
                key = (own_name, foreign_name, str(seed),
                       ",".join(layers), args.attack, args.fusion)
                if key in done:
                    continue
                print(f"[{run_no}/{total_runs}] {own_name} ← {foreign_name} "
                      f"(seed {seed})...", flush=True)
                cfg = LocalizationExpConfig(
                    window_size=args.window_size, stride=args.stride,
                    tis_threshold=args.threshold,
                    crosslink_max_distance=args.cross_distance,
                    models=[m.strip() for m in args.models.split(",")]
                           if args.models else LocalizationExpConfig().models,
                    layers=layers, epochs=args.epochs,
                    n_mixtures=args.mixtures, n_inserts=args.inserts,
                    insert_min=args.insert_min, insert_max=args.insert_max,
                    seed=seed, min_segment=args.min_segment,
                    fusion=args.fusion)
                try:
                    _, agg, _ = run_localization_experiment(
                        by_name[own_name].files, by_name[foreign_name].files,
                        cfg, progress=None,
                        attack_layer=args.attack or None)
                except Exception as ex:
                    print(f"    ПОМИЛКА: {ex}")
                    continue
                row = {"own": own_name, "foreign": foreign_name,
                       "seed": seed, "layers": ",".join(layers),
                       "attack": args.attack, "fusion": args.fusion,
                       "char_f1": round(agg.get("char_f1", float("nan")), 4),
                       "char_precision": round(agg.get("char_precision", float("nan")), 4),
                       "char_recall": round(agg.get("char_recall", float("nan")), 4),
                       "segment_f1": round(agg.get("segment_f1", float("nan")), 4),
                       "boundary_mae": round(agg.get("boundary_mae", float("nan")), 1),
                       "n_mixtures": agg.get("n_mixtures", 0)}
                writer.writerow(row)
                f.flush()
                print(f"    char-F1={row['char_f1']}  seg-F1={row['segment_f1']}  "
                      f"MAE={row['boundary_mae']}")

    # ── Зведення ────────────────────────────────────────────────────────
    with open(csv_path, encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f)
                if r["layers"] == ",".join(layers)
                and r["attack"] == args.attack and r["fusion"] == args.fusion]
    if rows:
        print("\n═══ ЗВЕДЕННЯ (по парах, середнє по seed) ═══")
        by_pair = {}
        for r in rows:
            by_pair.setdefault((r["own"], r["foreign"]), []).append(r)
        f1_all = []
        for (o, fo), rs in sorted(by_pair.items()):
            f1 = np.mean([float(r["char_f1"]) for r in rs])
            sf1 = np.mean([float(r["segment_f1"]) for r in rs])
            f1_all.append(f1)
            print(f"  {o:22s} ← {fo:18s}  char-F1={f1:.3f}  seg-F1={sf1:.3f}  "
                  f"(n={len(rs)})")
        print(f"  {'РАЗОМ':22s} {'':20s}  char-F1={np.mean(f1_all):.3f} "
              f"± {np.std(f1_all):.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())