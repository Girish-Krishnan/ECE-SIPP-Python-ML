import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from statsmodels.tsa.seasonal import seasonal_decompose

# Load the monthly CO2 dataset
co2 = sm.datasets.co2.load_pandas().data["co2"].resample("MS").mean().ffill()

# Perform additive seasonal decomposition
result = seasonal_decompose(co2, model="additive", period=12)

# Plot the decomposed components
fig = result.plot()
fig.set_size_inches(10, 8.4)
fig.suptitle("CO2: trend, season, and leftover", fontsize=16)
fig.tight_layout(rect=(0, 0, 1, 0.96))
fig.savefig("seasonal_decomposition.png", bbox_inches="tight", pad_inches=0.3)
plt.show()
