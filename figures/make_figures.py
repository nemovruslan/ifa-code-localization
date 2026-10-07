# -*- coding: utf-8 -*-
"""Генерує рисунки та зображення формул для статті (PNG у docs/figs/).

Запуск: python-runtime\\python.exe docs\\make_figures.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "figure.dpi": 200,
    "savefig.bbox": "tight",
    "axes.grid": True,
    "grid.alpha": 0.3,
})

FIGS = Path(__file__).parent / "figs"
FIGS.mkdir(parents=True, exist_ok=True)

BLUE, GREEN, RED, PURPLE, ORANGE = "#1565c0", "#2e7d32", "#c62828", "#6a1b9a", "#e65100"


# ── Fig 1: конвеєр методу ──────────────────────────────────────────────
def fig_pipeline():
    fig, ax = plt.subplots(figsize=(8.2, 6.2))
    ax.set_xlim(0, 10); ax.set_ylim(0, 13); ax.axis("off")
    boxes = [
        ("Input file T (n characters)", 11.8, "#e3f2fd"),
        ("Step 1. Overlapping windows\nw_i, length N, stride s", 10.4, "#e8f5e9"),
        ("Step 2. IFA features + adaptive\ndictionary; model collective\np_i = Σ ω_m p_m(w_i)", 8.7, "#fff3e0"),
        ("Step 3. Median smoothing of\nwindow scores", 7.2, "#f3e5f5"),
        ("Step 4. Character profile P(x)\n(triangular aggregation)", 5.9, "#e1f5fe"),
        ("Step 5. Hysteresis segmentation\n(t_low, t_high)", 4.4, "#fce4ec"),
        ("Step 6. Minimum-length filter", 3.0, "#e0f2f1"),
        ("Output: segments (b_i, e_i, author, score)", 1.6, "#fff8e1"),
    ]
    for text, y, color in boxes:
        box = FancyBboxPatch((1.4, y - 0.55), 7.2, 1.1,
                             boxstyle="round,pad=0.1", fc=color, ec="#607d8b", lw=1.2)
        ax.add_patch(box)
        ax.text(5.0, y, text, ha="center", va="center", fontsize=10)
    for i in range(len(boxes) - 1):
        y0 = boxes[i][1] - 0.6; y1 = boxes[i + 1][1] + 0.6
        ax.add_patch(FancyArrowPatch((5.0, y0), (5.0, y1),
                     arrowstyle="-|>", mutation_scale=16, color="#455a64", lw=1.6))
    # бічна гілка — спектр інваріантності
    box = FancyBboxPatch((0.05, 7.9), 1.15, 2.0, boxstyle="round,pad=0.05",
                         fc="#ede7f6", ec=PURPLE, lw=1.2)
    ax.add_patch(box)
    ax.text(0.62, 8.9, "Invariance\nspectrum\nL0 L1\nL2 L3", ha="center",
            va="center", fontsize=8.5, color=PURPLE)
    ax.add_patch(FancyArrowPatch((1.2, 8.9), (1.4, 8.7), arrowstyle="-|>",
                 mutation_scale=12, color=PURPLE, lw=1.3))
    fig.savefig(FIGS / "fig1_pipeline.png"); plt.close(fig)


# ── Fig 2: перекривні вікна + трикутне зважування ──────────────────────
def fig_windows():
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8.2, 4.6), height_ratios=[1, 1.2])
    N, s, n = 6, 2, 16
    a1.set_xlim(-0.5, n); a1.set_ylim(-0.5, 4.5); a1.axis("off")
    a1.text(n/2, 4.2, "Overlapping windows (N=6, s=2)", ha="center", fontsize=11)
    colors = plt.cm.viridis(np.linspace(0.2, 0.85, 6))
    row = 0
    for c, start in enumerate(range(0, n - N + 1, s)):
        a1.add_patch(mpatches.Rectangle((start, row*0.6), N, 0.5,
                     fc=colors[c % len(colors)], alpha=0.7, ec="k", lw=0.5))
        a1.text(start + N/2, row*0.6 + 0.25, f"w{c+1}", ha="center",
                va="center", fontsize=8, color="w")
        row += 1
    for x in range(n):
        a1.text(x + 0.5, -0.3, chr(97 + x), ha="center", fontsize=8, color="#888")

    # трикутна вагова функція
    x = np.linspace(0, N, 200)
    center = N / 2
    w = np.maximum(0.05, 1 - np.abs(x - center) / (N/2))
    a2.plot(x, w, color=PURPLE, lw=2)
    a2.fill_between(x, 0, w, color=PURPLE, alpha=0.15)
    a2.set_title("Triangular weight ω(x, w_i) inside a window", fontsize=11)
    a2.set_xlabel("position within window"); a2.set_ylabel("weight")
    a2.set_ylim(0, 1.1)
    fig.tight_layout(); fig.savefig(FIGS / "fig2_windows.png"); plt.close(fig)


# ── Fig 3: профіль + гістерезис ────────────────────────────────────────
def fig_profile_hysteresis():
    rng = np.random.default_rng(3)
    n = 400
    true = np.zeros(n); true[140:250] = 1  # чужий фрагмент
    prof = 0.85 - 0.7 * true + rng.normal(0, 0.08, n)
    prof = np.clip(np.convolve(prof, np.ones(9)/9, mode="same"), 0, 1)
    fig, ax = plt.subplots(figsize=(8.2, 3.6))
    ax.plot(prof, color=BLUE, lw=1.6, label="P(x) — own-probability profile")
    ax.axhline(0.6, color=GREEN, ls="--", lw=1, label="t_high = 0.6")
    ax.axhline(0.4, color=RED, ls="--", lw=1, label="t_low = 0.4")
    ax.axhspan(140, 250, color=RED, alpha=0.08)
    ax.fill_between(range(n), 0, 1, where=true > 0.5, color=RED, alpha=0.06)
    ax.text(195, 0.05, "ground-truth foreign", ha="center", color=RED, fontsize=9)
    ax.set_ylim(0, 1); ax.set_xlabel("character index x"); ax.set_ylabel("P(x)")
    ax.set_title("Character profile and hysteresis thresholds")
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout(); fig.savefig(FIGS / "fig3_profile.png"); plt.close(fig)


# ── Fig 4: K(k,d) — F1 та |D| ──────────────────────────────────────────
def fig_kkd():
    d = ["1", "3", "5", "10", "20", "∞"]
    f1 = [0.701, 0.710, 0.763, 0.783, 0.761, 0.762]
    D = [68, 69, 79, 103, 145, 167]
    x = np.arange(len(d))
    fig, ax1 = plt.subplots(figsize=(7.6, 4.2))
    ax2 = ax1.twinx()
    b = ax2.bar(x, D, color="#b0bec5", alpha=0.5, width=0.55, label="|D| (dictionary)")
    l = ax1.plot(x, f1, "-o", color=PURPLE, lw=2, ms=7, label="char-F1")
    ax1.set_xticks(x); ax1.set_xticklabels(d)
    ax1.set_xlabel("cross-link distance d"); ax1.set_ylabel("char-F1", color=PURPLE)
    ax2.set_ylabel("dictionary size |D|", color="#607d8b")
    ax1.set_ylim(0.66, 0.80); ax2.set_ylim(0, 200)
    ax1.axvline(3, color=GREEN, ls=":", lw=1)
    ax1.set_title("K(k, d): local cross-links beat unbounded at smaller |D|")
    ax1.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(FIGS / "fig4_kkd.png"); plt.close(fig)


# ── Fig 5: криві навчання ──────────────────────────────────────────────
def fig_learning():
    frac = [20, 40, 60, 80, 100]
    f1 = [0.472, 0.562, 0.631, 0.753, 0.762]
    sd = [0.275, 0.304, 0.268, 0.152, 0.160]
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.errorbar(frac, f1, yerr=sd, fmt="-o", color=GREEN, lw=2, ms=7,
                capsize=4, ecolor="#a5d6a7")
    ax.set_xlabel("training-code fraction, %"); ax.set_ylabel("char-F1")
    ax.set_title("Learning curve: accuracy vs training-code volume")
    ax.set_ylim(0, 1)
    fig.tight_layout(); fig.savefig(FIGS / "fig5_learning.png"); plt.close(fig)


# ── Fig 6: абляція ─────────────────────────────────────────────────────
def fig_ablation():
    names = ["Full\nmethod", "− local\nK(k,∞)", "Best single\nDense", "Single\nGMDH",
             "Baseline\nchar-LR", "SOTA\n[1]"]
    f1 = [0.588, 0.584, 0.583, 0.519, 0.508, 0.56]
    colors = [PURPLE, "#9575cd", "#b39ddb", "#90a4ae", "#bcaaa4", "#ef9a9a"]
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    bars = ax.bar(names, f1, color=colors, ec="k", lw=0.5)
    ax.axhline(0.56, color=RED, ls="--", lw=1)
    for b, v in zip(bars, f1):
        ax.text(b.get_x() + b.get_width()/2, v + 0.006, f"{v:.3f}",
                ha="center", fontsize=9)
    ax.set_ylabel("line-level F1 (test)")
    ax.set_title("Benchmark ablation and baselines (same split)")
    ax.set_ylim(0.4, 0.63)
    fig.tight_layout(); fig.savefig(FIGS / "fig6_ablation.png"); plt.close(fig)


# ── Fig 7: стійкість / злиття шарів ────────────────────────────────────
def fig_robustness():
    modes = ["log-odds", "uniform", "min"]
    clean = [0.754, 0.741, 0.581]
    attack = [0.594, 0.591, 0.510]
    x = np.arange(len(modes)); w = 0.36
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.bar(x - w/2, clean, w, color=GREEN, label="clean")
    ax.bar(x + w/2, attack, w, color=RED, alpha=0.8, label="under L2 attack")
    ax.set_xticks(x); ax.set_xticklabels(modes)
    ax.set_ylabel("char-F1"); ax.set_ylim(0, 0.85)
    ax.set_title("Layer-fusion modes: clean vs identifier-renaming attack")
    ax.legend()
    fig.tight_layout(); fig.savefig(FIGS / "fig7_robustness.png"); plt.close(fig)


# ── Fig 8: людина-ШІ vs людина-людина ──────────────────────────────────
def fig_humanai():
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    data = [0.615, 0.790]   # human↔AI: очищений корпус 01.10.2026 (20 пар × 5 зерен)
    err = [0.159, 0.127]
    bars = ax.bar(["human ↔ AI", "human ↔ human"], data, yerr=err,
                  color=[ORANGE, BLUE], capsize=6, ec="k", lw=0.5, width=0.5)
    for b, v in zip(bars, data):
        ax.text(b.get_x()+b.get_width()/2, v+0.02, f"{v:.3f}", ha="center", fontsize=10)
    ax.set_ylabel("char-F1"); ax.set_ylim(0, 1)
    ax.set_title("AI insertions are harder to localize than human ones")
    fig.tight_layout(); fig.savefig(FIGS / "fig8_humanai.png"); plt.close(fig)


# ── Fig 9: спектр канонікалізації ──────────────────────────────────────
def fig_layers():
    fig, ax = plt.subplots(figsize=(8.2, 3.0)); ax.axis("off")
    ax.set_xlim(0, 10); ax.set_ylim(0, 4)
    layers = [("L0\noriginal", "#e3f2fd"), ("L1\nformatting", "#e8f5e9"),
              ("L2\nidentifiers", "#fff3e0"), ("L3\ncomments", "#fce4ec")]
    for i, (t, c) in enumerate(layers):
        x = 0.5 + i * 2.3
        ax.add_patch(FancyBboxPatch((x, 1.4), 1.7, 1.3, boxstyle="round,pad=0.08",
                     fc=c, ec="#607d8b"))
        ax.text(x + 0.85, 2.05, t, ha="center", va="center", fontsize=9.5)
        ax.add_patch(FancyArrowPatch((x + 0.85, 1.4), (5.0, 0.7),
                     arrowstyle="-|>", mutation_scale=10, color="#90a4ae", lw=1))
    ax.add_patch(FancyBboxPatch((3.9, 0.05), 2.2, 0.6, boxstyle="round,pad=0.06",
                 fc="#ede7f6", ec=PURPLE))
    ax.text(5.0, 0.35, "weighted fusion  Σ λ_ℓ p_ℓ", ha="center", va="center",
            fontsize=9, color=PURPLE)
    ax.text(5.0, 3.4, "Invariance spectrum over canonicalization layers",
            ha="center", fontsize=11)
    fig.savefig(FIGS / "fig9_layers.png"); plt.close(fig)


# ── Формули як зображення (mathtext) ───────────────────────────────────
def render_formula(name, latex, fontsize=17):
    fig = plt.figure(figsize=(0.1, 0.1))
    fig.text(0.5, 0.5, f"${latex}$", ha="center", va="center", fontsize=fontsize)
    fig.savefig(FIGS / f"eq_{name}.png", bbox_inches="tight", pad_inches=0.08,
                transparent=False, facecolor="white")
    plt.close(fig)


def all_formulas():
    F = {
        "windows": r"w_i = T[\,i\,s : i\,s + N\,],\quad i = 0,\dots,\lfloor (n-N)/s \rfloor",
        "informativeness": r"P_j = \frac{V_j}{n_w}\cdot 100\%",
        "aggregate": r"\bar P_j = \mathrm{AGG}_{\,w \in W}\; P_j(w),\quad \mathrm{AGG}\in\{\mathrm{AVG},\,\mathrm{MAX},\,\mathrm{MIN}\}",
        "dictionary": r"\mathcal{D} = \{\, j : \bar P_j > T \,\}",
        "crosslink": r"\phi_{k,d}(w) = \{\, (\mathrm{suf}_k(u),\, \mathrm{pre}_k(v)) : |\,p(u)-p(v)\,|\leq d,\; u\neq v \,\}",
        "logodds": r"\omega_m = \max\left(0,\; \ln\frac{a_m}{1-a_m}\right),\qquad \tilde\omega_m = \omega_m \left/ \sum_{m'} \omega_{m'}\right.",
        "windowscore": r"p_i = \sum_{m=1}^{M} \tilde\omega_m\, p_m(w_i) \;\in [0,1]",
        "median": r"\tilde p_i = \mathrm{median}\,(p_{i-h},\dots,p_{i+h})",
        "triangular": r"\omega(x, w_i) = \max\left(\varepsilon,\; 1 - \frac{|x - c_i|}{N/2}\right)",
        "profile": r"P(x) = \frac{\sum_{i:\, x \in w_i} \omega(x, w_i)\, \tilde p_i}{\sum_{i:\, x \in w_i} \omega(x, w_i)}",
        "hysteresis": r"S(x)=\mathrm{foreign}\ \mathrm{if}\ P(x)<t_{low};\ \ \mathrm{own}\ \mathrm{if}\ P(x)>t_{high};\ \ \mathrm{else}\ S(x^{-})",
        "fusion": r"P^{\Lambda}(x) = \frac{\sum_{\ell} \lambda_\ell\, P^{(\ell)}(x)}{\sum_{\ell} \lambda_\ell},\qquad \lambda_\ell = \ln\frac{A_\ell}{1-A_\ell}",
        "neighbor": r"\hat s_r = \frac{1}{2\kappa+1}\sum_{t=r-\kappa}^{r+\kappa} s_t",
        "linelabel": r"\hat y_r = [\, \hat s_r < \tau \,],\qquad \tau=\arg\max_{\tau'} F_1^{\,val}(\tau')",
        "f1": r"F_1 = \frac{2\,\mathrm{TP}}{2\,\mathrm{TP} + \mathrm{FP} + \mathrm{FN}}",
        "advantage": r"P^{adv} = \frac{A_{cross} - A_{base}}{A_{base}}\cdot 100\%",
        "complexity": r"\mathcal{O}\!\left(|W|\,(N + U\,d\,|k|) + |W|\,M\,C_{pred}\right)",
    }
    for name, latex in F.items():
        render_formula(name, latex)
    return list(F.keys())


# ── Fig 9: рядково-центроване формування МВД з блоками ознак ──────────
def fig_blocks():
    names = ["Run windows\n(baseline IDA)", "Line-centred\nctx", "ctx + line", "ctx + line\n+ neighbours",
             "blocks\n(file-grouped)", "+ contrast,\ntokens, GBDT\n(file-grouped)", "SOTA\n[1]"]
    # file-grouped: блоки — 3 зерна (hcab_line_models_grouped*.csv); фінальна конфігурація —
    # hcab_gbdt_grouped_tok.csv, gbdt:ctx+line+nb+rel, 3 зерна
    f1_all = [0.588, 0.594, 0.630, 0.642, 0.619, 0.656, 0.56]
    f1_triv = [0.535, 0.531, 0.633, 0.624, 0.582, 0.634, None]
    x = np.arange(len(names)); w = 0.38
    fig, ax = plt.subplots(figsize=(9.4, 4.4))
    ax.bar(x - w/2, f1_all, w, color=[PURPLE, "#9575cd", "#7e57c2", "#5e35b1", "#283593", "#1a237e", "#ef9a9a"],
           ec="k", lw=0.5, label="all lines")
    ax.bar(x[:6] + w/2, f1_triv[:6], w, color="#b0bec5", ec="k", lw=0.5, label="trivial lines only")
    for i, v in enumerate(f1_all):
        ax.text(x[i] - w/2, v + 0.006, f"{v:.3f}", ha="center", fontsize=8)
    for i, v in enumerate(f1_triv[:6]):
        ax.text(x[i] + w/2, v + 0.006, f"{v:.3f}", ha="center", fontsize=8)
    ax.axhline(0.56, color=RED, ls="--", lw=1)
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=8.5)
    ax.set_ylabel("line-level F1 (test)"); ax.set_ylim(0.45, 0.70)

    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout(); fig.savefig(FIGS / "fig9_blocks.png"); plt.close(fig)


if __name__ == "__main__":
    fig_pipeline(); fig_windows(); fig_profile_hysteresis(); fig_kkd()
    fig_learning(); fig_ablation(); fig_robustness(); fig_humanai(); fig_layers(); fig_blocks()
    keys = all_formulas()
    print("Рисунки та формули створено у", FIGS)
    print("Формул:", len(keys))