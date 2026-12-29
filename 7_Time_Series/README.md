# 7. Signals over time

<img src="assets/hero.gif" alt="A forecast extending a seasonal wave" width="520"/>

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Girish-Krishnan/ECE-SIPP-Python-ML/blob/main/7_Time_Series/time_series_tutorials.ipynb)

About 60 minutes. Do [Section 1](../1_Foundations/README.md) first. Notebook: [time_series_tutorials.ipynb](time_series_tutorials.ipynb).

You will smooth CO2 with a 12-month average and say why that is a low-pass filter, split trend, season, and leftover, and forecast two held-out years and only then look at the error.

The series ships inside statsmodels (`datasets.co2`). No download. A spike in the autocorrelation at 12 months is the season.

<img src="assets/holdout.png" alt="Earlier years are for fitting, the last two years are held out" width="520"/>

Try this after the notebook. Warm-up: rolling window 3 versus 36. Which one still shows the year? Stretch: Holt-Winters with `seasonal=None`. How much does the holdout error grow?

Next: [Section 8](../8_Reinforcement_Learning/README.md).
