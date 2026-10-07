"""Формування звітів: Excel (openpyxl), HTML з графіками (CSS-бари), CSV.

Структура Excel відтворює Таблиці 1–4 статті:
- лист на кожен сценарій — рядки серій (варіанти baseline/crosslink,
  4 показники, розмір словника);
- зведений лист із агрегованими P по сценаріях і рядком Total;
- лист із метаданими прогону (параметри, seed, дата).

Усі числа — з крапкою як десятковим роздільником.
"""
from __future__ import annotations

import csv
import html
import json
import logging
from datetime import datetime
from pathlib import Path

from .evaluation import ADVANTAGE_KEYS
from .experiment import SCENARIO_TITLES, ExperimentResult

log = logging.getLogger("authorship")

_METRICS = [("window_best", "Вікна best"), ("window_avg", "Вікна avg"),
            ("class_best", "Класи best"), ("class_avg", "Класи avg")]
_ADV_TITLES = {"P_window_best": "P вікна best, %", "P_window_avg": "P вікна avg, %",
               "P_class_best": "P класи best, %", "P_class_avg": "P класи avg, %"}


def build_reports(result: ExperimentResult, out_dir) -> dict:
    """Створює звіти. Повертає {назва: шлях}."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}

    csv_path = out_dir / "results_raw.csv"
    _write_csv(result, csv_path)
    paths["csv"] = csv_path

    _write_ui_tsv(result, out_dir)   # ui_series.tsv + ui_summary.tsv (для десктопного UI)

    html_path = out_dir / "report.html"
    _write_html(result, html_path)
    paths["html"] = html_path

    try:
        xlsx_path = out_dir / "results.xlsx"
        _write_excel(result, xlsx_path)
        paths["excel"] = xlsx_path
    except ImportError:
        log.warning("openpyxl недоступний — Excel-звіт пропущено (є CSV/HTML).")

    cfg_path = out_dir / "config_used.json"
    result.config.save(cfg_path)
    paths["config"] = cfg_path
    return paths


# ═══════════════════════════ helpers ═══════════════════════════════════

def _fmt(x, digits=2):
    """Число з крапкою або N/A."""
    if x is None:
        return "N/A"
    try:
        if x != x:  # NaN
            return "N/A"
        return f"{x:.{digits}f}"
    except (TypeError, ValueError):
        return str(x)


def _pct(x):
    return _fmt(x * 100 if x is not None and x == x else None)


def _series_rows(result: ExperimentResult):
    """Плоскі рядки: серія × варіант."""
    for r in result.series_results:
        for variant_name, v in (("baseline", r.baseline), ("crosslink", r.crosslink)):
            yield {
                "series": r.spec.id, "label": r.spec.label,
                "scenario": r.spec.scenario, "variant": variant_name,
                "n_features": v.n_features,
                "n_windows": r.n_windows, "n_classes": r.n_classes,
                "window_best": v.window_best, "window_avg": v.window_avg,
                "class_best": v.class_best, "class_avg": v.class_avg,
                "champion": v.champion, "error": r.error,
            }


# ═══════════════════════════ CSV ═══════════════════════════════════════

def _write_csv(result: ExperimentResult, path: Path) -> None:
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["series", "label", "scenario", "variant", "n_features",
                    "n_windows", "n_classes", "window_best", "window_avg",
                    "class_best", "class_avg", "champion",
                    "P_window_best", "P_window_avg", "P_class_best",
                    "P_class_avg", "error"])
        adv_by_series = {r.spec.id: r.advantage for r in result.series_results}
        for row in _series_rows(result):
            adv = adv_by_series.get(row["series"], {})
            w.writerow([
                row["series"], row["label"], row["scenario"], row["variant"],
                row["n_features"], row["n_windows"], row["n_classes"],
                _fmt(_x100(row["window_best"])), _fmt(_x100(row["window_avg"])),
                _fmt(_x100(row["class_best"])), _fmt(_x100(row["class_avg"])),
                row["champion"],
                _fmt(adv.get("P_window_best")), _fmt(adv.get("P_window_avg")),
                _fmt(adv.get("P_class_best")), _fmt(adv.get("P_class_avg")),
                row["error"],
            ])


def _x100(x):
    return None if x is None or x != x else x * 100


# ═══════════════════ TSV для десктопного UI (JavaFX) ═══════════════════

def _write_ui_tsv(result: ExperimentResult, out_dir: Path) -> None:
    """Прості TSV без лапок — легко парсяться в Java (labels не мають табів)."""
    adv_by_series = {r.spec.id: r.advantage for r in result.series_results}

    lines = ["series\tlabel\tscenario\tvariant\tn_features\tn_windows"
             "\tn_classes\twindow_best\twindow_avg\tclass_best\tclass_avg"
             "\tchampion\tP_window_best\tP_window_avg\tP_class_best"
             "\tP_class_avg\terror"]
    for row in _series_rows(result):
        adv = adv_by_series.get(row["series"], {})
        cells = [row["series"], row["label"], row["scenario"], row["variant"],
                 str(row["n_features"]), str(row["n_windows"]), str(row["n_classes"]),
                 _fmt(_x100(row["window_best"])), _fmt(_x100(row["window_avg"])),
                 _fmt(_x100(row["class_best"])), _fmt(_x100(row["class_avg"])),
                 row["champion"] or "",
                 _fmt(adv.get("P_window_best")), _fmt(adv.get("P_window_avg")),
                 _fmt(adv.get("P_class_best")), _fmt(adv.get("P_class_avg")),
                 row["error"] or ""]
        lines.append("\t".join(c.replace("\t", " ") for c in cells))
    (out_dir / "ui_series.tsv").write_text("\n".join(lines), encoding="utf-8")

    lines = ["scenario\ttitle\tn_series\tP_window_best\tP_window_avg"
             "\tP_class_best\tP_class_avg"]
    for scenario, agg in result.scenario_aggregate.items():
        lines.append("\t".join([
            scenario, SCENARIO_TITLES.get(scenario, scenario),
            str(agg["n_series"])]
            + [_fmt(agg.get(k)) for k in ADVANTAGE_KEYS]))
    t = result.total_aggregate
    lines.append("\t".join(["total", "Разом (Total)", str(t.get("n_series", 0))]
                           + [_fmt(t.get(k)) for k in ADVANTAGE_KEYS]))
    (out_dir / "ui_summary.tsv").write_text("\n".join(lines), encoding="utf-8")


# ═══════════════════════════ Excel ═════════════════════════════════════

def _write_excel(result: ExperimentResult, path: Path) -> None:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill

    wb = Workbook()
    wb.remove(wb.active)
    head_font = Font(bold=True)
    head_fill = PatternFill("solid", fgColor="DDEBF7")

    def style_header(ws, ncols):
        for c in range(1, ncols + 1):
            cell = ws.cell(row=1, column=c)
            cell.font = head_font
            cell.fill = head_fill
            cell.alignment = Alignment(horizontal="center")

    # ── Лист на кожен сценарій ──────────────────────────────────────────
    by_scenario = {}
    for r in result.series_results:
        by_scenario.setdefault(r.spec.scenario, []).append(r)

    header = ["Серія", "Підпис", "Варіант", "|D| ознак", "Вікон", "Класів",
              "Вікна best, %", "Вікна avg, %", "Класи best, %", "Класи avg, %",
              "Чемпіон", "P вікна best, %", "P вікна avg, %",
              "P класи best, %", "P класи avg, %", "Помилка"]

    for scenario, rs in by_scenario.items():
        title = SCENARIO_TITLES.get(scenario, scenario)[:31]
        ws = wb.create_sheet(title)
        ws.append(header)
        style_header(ws, len(header))
        for r in rs:
            for vname, v in (("baseline", r.baseline), ("crosslink", r.crosslink)):
                adv = r.advantage if vname == "crosslink" else {}
                ws.append([
                    r.spec.id, r.spec.label, vname, v.n_features,
                    r.n_windows, r.n_classes,
                    _num(v.window_best), _num(v.window_avg),
                    _num(v.class_best), _num(v.class_avg),
                    v.champion,
                    _raw(adv.get("P_window_best")), _raw(adv.get("P_window_avg")),
                    _raw(adv.get("P_class_best")), _raw(adv.get("P_class_avg")),
                    r.error,
                ])
        for col, width in zip("ABCDEFGHIJKLMNOP",
                              [8, 34, 11, 10, 8, 8, 13, 13, 13, 13, 26, 14, 14, 14, 14, 24]):
            ws.column_dimensions[col].width = width

    # ── Зведений лист (Таблиця 4) ───────────────────────────────────────
    ws = wb.create_sheet("Зведення")
    ws.append(["Сценарій", "Серій"] + [_ADV_TITLES[k] for k in ADVANTAGE_KEYS])
    style_header(ws, 6)
    for scenario, agg in result.scenario_aggregate.items():
        ws.append([SCENARIO_TITLES.get(scenario, scenario), agg["n_series"]]
                  + [_raw(agg.get(k)) for k in ADVANTAGE_KEYS])
    t = result.total_aggregate
    ws.append(["Разом (Total)", t.get("n_series", 0)]
              + [_raw(t.get(k)) for k in ADVANTAGE_KEYS])
    ws.cell(row=ws.max_row, column=1).font = head_font
    for col, width in zip("ABCDEF", [22, 8, 16, 16, 16, 16]):
        ws.column_dimensions[col].width = width

    # ── Метадані ────────────────────────────────────────────────────────
    ws = wb.create_sheet("Метадані")
    ws.append(["Параметр", "Значення"])
    style_header(ws, 2)
    meta = json.loads(result.config.to_json())
    for k, v in meta.items():
        ws.append([k, json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v])
    ws.append(["started_at", result.started_at])
    ws.append(["finished_at", result.finished_at])
    ws.append(["generated", datetime.now().isoformat(timespec="seconds")])
    ws.column_dimensions["A"].width = 24
    ws.column_dimensions["B"].width = 60

    wb.save(path)


def _num(x):
    """Частка → відсотки числом (для Excel) або None."""
    return None if x is None or x != x else round(x * 100, 2)


def _raw(x):
    return None if x is None or (isinstance(x, float) and x != x) else round(x, 2)


# ═══════════════════════════ HTML ══════════════════════════════════════

_CSS = """
body{font-family:'Segoe UI',Arial,sans-serif;margin:24px;color:#263238;max-width:1200px}
h1{color:#1a237e}h2{color:#283593;border-bottom:2px solid #c5cae9;padding-bottom:4px;margin-top:32px}
table{border-collapse:collapse;width:100%;margin:12px 0;font-size:13px}
th,td{border:1px solid #cfd8dc;padding:5px 8px;text-align:right}
th{background:#e8eaf6;text-align:center}
td:nth-child(1),td:nth-child(2),td:nth-child(3){text-align:left}
tr.total td{font-weight:bold;background:#fff8e1}
.pos{color:#2e7d32;font-weight:bold}.neg{color:#c62828}
.bar-row{display:flex;align-items:center;margin:3px 0;font-size:12px}
.bar-label{width:260px;text-align:right;padding-right:8px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.bar-track{flex:1;background:#eceff1;height:18px;position:relative;border-radius:3px}
.bar-fill{height:100%;border-radius:3px;background:#5c6bc0}
.bar-fill.neg{background:#ef5350}
.bar-val{padding-left:8px;width:70px}
.meta{font-size:12px;color:#607d8b}
@media print{body{margin:8mm}}
"""


def _write_html(result: ExperimentResult, path: Path) -> None:
    parts = ["<!DOCTYPE html><html lang='uk'><head><meta charset='utf-8'>",
             "<title>Звіт: атрибуція авторства</title>",
             f"<style>{_CSS}</style></head><body>",
             "<h1>Експериментальне дослідження атрибуції авторства</h1>",
             f"<p class='meta'>Прогін: {html.escape(result.started_at)} — "
             f"{html.escape(result.finished_at)} · seed={result.config.seed} · "
             f"N={result.config.window_size} · T={result.config.tis_threshold}% "
             f"({result.config.filter_mode}) · режим: {result.config.classification_mode}</p>"]

    # ── Таблиці по сценаріях ────────────────────────────────────────────
    by_scenario = {}
    for r in result.series_results:
        by_scenario.setdefault(r.spec.scenario, []).append(r)

    for scenario, rs in by_scenario.items():
        parts.append(f"<h2>{html.escape(SCENARIO_TITLES.get(scenario, scenario))}</h2>")
        parts.append("<table><tr><th>Серія</th><th>Підпис</th><th>Варіант</th>"
                     "<th>|D|</th><th>Вікон</th><th>Класів</th>"
                     "<th>Вікна best,%</th><th>Вікна avg,%</th>"
                     "<th>Класи best,%</th><th>Класи avg,%</th><th>Чемпіон</th></tr>")
        for r in rs:
            for vname, v in (("baseline", r.baseline), ("crosslink", r.crosslink)):
                parts.append(
                    f"<tr><td>{html.escape(r.spec.id)}</td>"
                    f"<td>{html.escape(r.spec.label)}</td><td>{vname}</td>"
                    f"<td>{v.n_features}</td><td>{r.n_windows}</td><td>{r.n_classes}</td>"
                    f"<td>{_pct(v.window_best)}</td><td>{_pct(v.window_avg)}</td>"
                    f"<td>{_pct(v.class_best)}</td><td>{_pct(v.class_avg)}</td>"
                    f"<td style='text-align:left'>{html.escape(v.champion or (r.error and 'N/A: ' + r.error) or '')}</td></tr>")
        parts.append("</table>")

        # Перевага P по серіях сценарію (стовпчикова діаграма)
        parts.append("<h3>Перевага крос-зв'язків P по серіях, %</h3>")
        vals = [(r.spec.id + " " + r.spec.label, r.advantage.get("P_class_avg"))
                for r in rs]
        parts.append(_bar_chart(vals))

    # ── Зведення (Таблиця 4) ────────────────────────────────────────────
    parts.append("<h2>Зведення по сценаріях (перевага P, %)</h2>")
    parts.append("<table><tr><th>Сценарій</th><th>Серій</th>"
                 + "".join(f"<th>{_ADV_TITLES[k]}</th>" for k in ADVANTAGE_KEYS)
                 + "</tr>")
    for scenario, agg in result.scenario_aggregate.items():
        parts.append(f"<tr><td>{html.escape(SCENARIO_TITLES.get(scenario, scenario))}</td>"
                     f"<td>{agg['n_series']}</td>"
                     + "".join(f"<td>{_signed(agg.get(k))}</td>" for k in ADVANTAGE_KEYS)
                     + "</tr>")
    t = result.total_aggregate
    parts.append(f"<tr class='total'><td>Разом (Total)</td><td>{t.get('n_series', 0)}</td>"
                 + "".join(f"<td>{_signed(t.get(k))}</td>" for k in ADVANTAGE_KEYS)
                 + "</tr></table>")

    # Порівняння сценаріїв (діаграма)
    parts.append("<h3>Порівняння сценаріїв: P класи avg, %</h3>")
    parts.append(_bar_chart([(SCENARIO_TITLES.get(s, s), a.get("P_class_avg"))
                             for s, a in result.scenario_aggregate.items()]))

    parts.append("<h2>Конфігурація прогону</h2><pre class='meta'>"
                 + html.escape(result.config.to_json()) + "</pre>")
    parts.append("</body></html>")

    path.write_text("\n".join(parts), encoding="utf-8")


def _signed(x):
    if x is None or (isinstance(x, float) and x != x):
        return "N/A"
    cls = "pos" if x >= 0 else "neg"
    return f"<span class='{cls}'>{x:+.2f}</span>"


def _bar_chart(items: list) -> str:
    """CSS-стовпчикова діаграма (працює без matplotlib, друкується)."""
    vals = [v for _, v in items if v is not None and v == v]
    if not vals:
        return "<p class='meta'>Немає даних для діаграми.</p>"
    max_abs = max(abs(v) for v in vals) or 1.0
    rows = []
    for label, v in items:
        if v is None or v != v:
            continue
        width = abs(v) / max_abs * 100
        neg = " neg" if v < 0 else ""
        rows.append(
            f"<div class='bar-row'><div class='bar-label' title='{html.escape(label)}'>"
            f"{html.escape(label)}</div><div class='bar-track'>"
            f"<div class='bar-fill{neg}' style='width:{width:.1f}%'></div></div>"
            f"<div class='bar-val'>{v:+.2f}%</div></div>")
    return "".join(rows)