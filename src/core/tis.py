"""МІД (межа інформативної достатності, TIS) → адаптивний словник.

Для кожної ознаки i у вікні обчислюється показник інформативності:

    P_i = (V_i / n) * 100%

де V_i — кількість використань ознаки i у вікні, n — кількість символів
у вікні. Далі P_i агрегується по всіх вікнах (AVG / MAX / MIN) і ознака
входить до адаптивного словника, якщо агрегат перевищує поріг T.
"""
from __future__ import annotations

from collections import defaultdict


def informativeness(feature_counts: dict, window_len: int) -> dict:
    """{ознака: V_i} → {ознака: P_i у %} для одного вікна."""
    if window_len <= 0:
        return {}
    scale = 100.0 / window_len
    return {f: v * scale for f, v in feature_counts.items()}


def build_adaptive_dictionary(per_window_counts: list, window_lens: list,
                              threshold: float, filter_mode: str = "AVG") -> list:
    """Формує адаптивний словник МВД.

    per_window_counts — список словників {ознака: V_i} (одне вікно = один
    словник), window_lens — довжини вікон у символах. Повертає
    відсортований список ознак, чий агрегований P_i перевищує threshold.
    """
    n_windows = len(per_window_counts)
    if n_windows == 0:
        return []

    agg = {}
    if filter_mode == "AVG":
        sums = defaultdict(float)
        for counts, wl in zip(per_window_counts, window_lens):
            for f, p in informativeness(counts, wl).items():
                sums[f] += p
        # відсутність ознаки у вікні = 0, тому ділимо на кількість усіх вікон
        agg = {f: s / n_windows for f, s in sums.items()}
    elif filter_mode == "MAX":
        for counts, wl in zip(per_window_counts, window_lens):
            for f, p in informativeness(counts, wl).items():
                if p > agg.get(f, float("-inf")):
                    agg[f] = p
    elif filter_mode == "MIN":
        # MIN по всіх вікнах: ознака, відсутня хоч в одному вікні, має P=0
        seen_in = defaultdict(int)
        mins = {}
        for counts, wl in zip(per_window_counts, window_lens):
            for f, p in informativeness(counts, wl).items():
                seen_in[f] += 1
                if f not in mins or p < mins[f]:
                    mins[f] = p
        agg = {f: (mins[f] if seen_in[f] == n_windows else 0.0) for f in mins}
    else:
        raise ValueError(f"Невідомий filter_mode: {filter_mode}")

    return sorted(f for f, p in agg.items() if p > threshold)
