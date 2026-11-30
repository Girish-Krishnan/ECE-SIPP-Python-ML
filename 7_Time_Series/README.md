# 7 · Signals over time

<img src="assets/hero.gif" alt="A forecast extending a seasonal wave" width="520"/>

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Girish-Krishnan/ECE-SIPP-Python-ML/blob/main/7_Time_Series/time_series_tutorials.ipynb)

| | |
| --- | --- |
| Difficulty | warm-up |
| Time | about 60 minutes |
| Notebook | [time_series_tutorials.ipynb](time_series_tutorials.ipynb) |

**You will be able to**

- Smooth CO₂ with a 12-month average and say why that is a low-pass filter.
- Split trend, season, and leftover.
- Forecast two held-out years and only then look at the error.

The series ships inside statsmodels (`datasets.co2`). No download. A spike in the autocorrelation at 12 months is the season.

## Try this

- `warm-up` — Rolling window 3 versus 36. Which one still shows the year?
- `stretch` — Holt-Winters with `seasonal=None`. How much does the holdout error grow?
