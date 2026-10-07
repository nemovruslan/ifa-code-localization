"""Оркестрація прогону: всі серії, агрегація, checkpointing, прогрес, лог.

- Після запуску — повна автономність: помилка окремої серії логується,
  прогін продовжується.
- Результат кожної завершеної серії одразу зберігається на диск
  (out_dir/checkpoints/series_<id>.json); прогін можна відновити.
- Всі джерела випадковості ініціалізуються з cfg.seed (відтворюваність).
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from .config import ExperimentConfig
from .evaluation import ADVANTAGE_KEYS, mean_std
from .series import SeriesResult, run_series

log = logging.getLogger("authorship")

SCENARIO_TITLES = {
    "intra_language": "Внутрішньомовний",
    "cross_language": "Міжмовний",
    "human_ai": "Human-AI",
    "custom": "Власні серії",
}


@dataclass
class ExperimentResult:
    config: ExperimentConfig
    series_results: list                       # list[SeriesResult]
    scenario_aggregate: dict = field(default_factory=dict)  # {scenario: {P_*: mean}}
    total_aggregate: dict = field(default_factory=dict)     # {P_*: weighted mean}
    started_at: str = ""
    finished_at: str = ""

    def to_dict(self) -> dict:
        return {
            "config": json.loads(self.config.to_json()),
            "series_results": [r.to_dict() for r in self.series_results],
            "scenario_aggregate": self.scenario_aggregate,
            "total_aggregate": self.total_aggregate,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }


def setup_logging(out_dir: Path) -> Path:
    """Структурований лог: файл на прогін + консоль."""
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / f"run_{datetime.now():%Y%m%d_%H%M%S}.log"
    logger = logging.getLogger("authorship")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(fmt)
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(ch)
    return log_path


def _ckpt_path(out_dir: Path, series_id: str) -> Path:
    safe = re.sub(r"[^\w.\-]", "_", series_id)
    return out_dir / "checkpoints" / f"series_{safe}.json"


def run_experiment(authors: list, series: list, cfg: ExperimentConfig,
                   progress=None, out_dir=Path("results"),
                   resume: bool = True) -> ExperimentResult:
    """Виконує всі увімкнені серії з checkpointing-ом та агрегацією."""
    out_dir = Path(out_dir)
    (out_dir / "checkpoints").mkdir(parents=True, exist_ok=True)

    enabled = [s for s in series if s.enabled]
    total = len(enabled)
    results = []
    started = datetime.now().isoformat(timespec="seconds")

    def report(stage, frac):
        if progress:
            progress(stage, frac)

    for i, spec in enumerate(enabled):
        ckpt = _ckpt_path(out_dir, spec.id)
        base_frac = i / max(total, 1)

        if resume and ckpt.exists():
            try:
                data = json.loads(ckpt.read_text(encoding="utf-8"))
                results.append(SeriesResult.from_dict(data))
                log.info("Серія %s відновлена з контрольної точки.", spec.id)
                report(f"серія {spec.id}: відновлено з checkpoint", base_frac)
                continue
            except Exception as ex:
                log.warning("Пошкоджена контрольна точка %s: %s", ckpt, ex)

        log.info("Серія %s (%d/%d): %s", spec.id, i + 1, total, spec.label)

        def series_progress(stage, frac, _b=base_frac):
            report(f"[{i + 1}/{total}] {stage}", _b + frac / max(total, 1))

        try:
            res = run_series(spec, authors, cfg, series_progress)
        except Exception as ex:
            log.exception("Серія %s впала: %s", spec.id, ex)
            from .evaluation import VariantResult
            res = SeriesResult(spec=spec, baseline=VariantResult(),
                               crosslink=VariantResult(), advantage={},
                               error=str(ex))
        results.append(res)
        ckpt.write_text(json.dumps(res.to_dict(), ensure_ascii=False, indent=1),
                        encoding="utf-8")

    scenario_agg, total_agg = aggregate(results)
    report("готово", 1.0)

    return ExperimentResult(
        config=cfg, series_results=results,
        scenario_aggregate=scenario_agg, total_aggregate=total_agg,
        started_at=started,
        finished_at=datetime.now().isoformat(timespec="seconds"),
    )


def aggregate(results: list) -> tuple:
    """Агрегація 6.9: по сценарію — просте середнє P по серіях;
    Total — середнє, зважене за кількістю серій у сценаріях
    (еквівалентно простому середньому по всіх серіях)."""
    by_scenario = {}
    for r in results:
        by_scenario.setdefault(r.spec.scenario, []).append(r)

    scenario_agg = {}
    for scenario, rs in by_scenario.items():
        agg = {"n_series": len(rs)}
        for key in ADVANTAGE_KEYS:
            mean, _ = mean_std([r.advantage.get(key) for r in rs])
            agg[key] = mean
        scenario_agg[scenario] = agg

    total_agg = {"n_series": len(results)}
    for key in ADVANTAGE_KEYS:
        mean, _ = mean_std([r.advantage.get(key) for r in results])
        total_agg[key] = mean

    return scenario_agg, total_agg
