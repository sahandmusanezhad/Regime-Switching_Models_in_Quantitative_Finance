import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

# Download historical data for the S&P 500 index
data = yf.download('^GSPC', start='2010-01-01', end='2023-01-01', auto_adjust=True)
data['Returns'] = np.log(data['Close'] / data['Close'].shift(1))
data = data.dropna()

plt.figure(figsize=(10, 6))
plt.plot(data.index, data['Returns'], label='Log Returns')
plt.title('S&P 500 Log Returns')
plt.xlabel('Date')
plt.ylabel('Log Returns')
plt.legend()
plt.show()


# Define the Markov regime-switching model with two states
model = MarkovRegression(data['Returns'], k_regimes=2, switching_variance=True)
results = model.fit()

# Display the summary of the fitted model
print(results.summary())

# Plot the smoothed probabilities of being in each regime
fig, ax = plt.subplots(figsize=(10, 6))

ax.plot(data.index, data['Returns'], label='Log Returns', color='black')
ax.fill_between(data.index, 0, results.smoothed_marginal_probabilities[0], color='blue', alpha=0.3, label='Low Volatility Regime')
ax.fill_between(data.index, 0, results.smoothed_marginal_probabilities[1], color='red', alpha=0.3, label='High Volatility Regime')

ax.set_title('S&P 500 Returns With Regime Probabilities')
ax.set_xlabel('Date')
ax.set_ylabel('Returns')
ax.legend()
plt.show()