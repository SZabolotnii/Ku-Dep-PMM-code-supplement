# WP-E1 / WP-E2 — відтворювані результати

Дата прогону: 2026-07-18. У кожній клітині 1000 реплік; усі seeds зафіксовані
в `manifest.json`. Запускати з плаского пакета `experiments/` через Homebrew
Python, у якому доступний NumPy:

```bash
cd experiments
/opt/homebrew/bin/python3 phaseE_adaptive_gaussian.py all \
  --reps 1000 --output-dir ../results/wp_e1_e2
/opt/homebrew/bin/python3 verify_wp_e1_e2.py ../results/wp_e1_e2
```

Після додавання trust-region/fallback guards повний прогін повторено двічі;
обидва post-guard прогони дали byte-identical replication і summary CSV.
AR oracle використовує 64 коваріаційні лаги: точний WP-T2 tail check відхиляє
старе $K=12$ при $\rho=0.8$, тоді як $K=64$ дає похибку $<10^{-5}$ у
location-oracle $g_{\rm dep}$.

## WP-E1: kernel-score benchmark

`adaptive_kernel` — двофолдова cross-fitted Gaussian-KDE оцінка score після
oracle-known inverse MA/AR filtering. Це навмисно сприятливий benchmark для
dep-PMM, але **не** повна реалізація Drost--Klaassen--Werker. Непараметрично
оцінюється score; параметр фільтра в MC відомий.

Регулярні Gamma(4) клітини дають головний manuscript-facing висновок:

| клітина | dep-NW / OLS | adaptive / OLS | частка adaptive information у dep-NW |
|---|---:|---:|---:|
| MA b=0, n=500 | 0.756 | 0.676 | 0.894 |
| MA b=0.4, n=500 | 0.748 | 0.689 | 0.922 |
| MA b=0.8, n=500 | 0.772 | 0.746 | 0.967 |
| MA b=0.8, n=1000 | 0.803 | 0.739 | 0.920 |

Частка information обчислена як `g_adaptive / g_dep`, оскільки
`J proportional 1/g`. Отже структурований dep-PMM бере 89--97% інформації
feasible kernel-score benchmark у перевірених регулярних клітинах `n>=500`.

Finite-sample межа видима прямо: MA b=0.8, Gamma(4), n=200 дає 0.820 для
dep-NW проти 0.857 для adaptive. Непараметричний score ще шумніший, тому
dep-PMM фактично кращий у цій клітині. При n=1000 порядок змінюється на
користь adaptive (0.739 проти 0.803), як і має бути.

**Exp rows не можна подавати як semiparametric efficiency bound.** Shifted
Exponential має moving support і порушує регулярну location-score постановку;
ці рядки збережені як boundary-sensitivity control та явно позначені
`nonregular_moving_support`. У них smoothed KDE score часто програє dep-PMM,
і це не спростовує DKW.

## WP-E2: Gaussian neutrality

Перевірено 8 клітин MA/AR x dependence 0.4/0.8 x n 200/1000. Oracle-відношення
`Var(full lag-augmented) / Var(local)` лежить у межах 0.9995--1.0008;
максимальне відхилення від 1 дорівнює 0.0008. Це прямо підтверджує потрібну
нейтральність крос-лагового розширення за гауссовості.

Plug-in full/local при n=1000 дорівнює 1.008--1.063: асимптотично нульовий
oracle-приріст у скінченній вибірці має до 6.3% nuisance-cost. Це не треба
маскувати: Gaussian neutrality є oracle-твердженням, а не гарантією нульової
plug-in ціни.

## Артефакти

- `wp_e1_adaptive_replications.csv` — 14,000 per-replication рядків;
- `wp_e1_adaptive_summary.csv` — 14 клітин WP-E1;
- `wp_e2_gaussian_replications.csv` — 8,000 per-replication рядків;
- `wp_e2_gaussian_summary.csv` — 8 клітин WP-E2;
- `manifest.json` — seeds, дизайн, версія NumPy і gate definition.
