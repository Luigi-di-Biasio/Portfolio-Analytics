# Portfolio-Analytics
This project implements an asset allocation strategy that combines momentum selection and risk-parity weighting. The goal is to test whether rotating between a small set of liquid ETFs based on recent performance can improve returns compared to a passive benchmark.

The strategy runs as a Python backtest using historical price data.

Each month the portfolio is rebalanced using the following rules:
	1.	Calculate 6-month momentum for each asset in the universe.
	2.	Rank assets by momentum.
	3.	Select the top two assets.
	4.	Allocate capital using inverse volatility weights based on the past 63 trading days.
	5.	Execute the rebalance on the next trading day after month-end.

This approach attempts to capture persistent trends while reducing concentration risk by scaling positions according to volatility.

Asset universe

The base universe includes four highly liquid ETFs representing different asset classes:
	•	SPY – US equities
	•	QQQ – US technology equities
	•	TLT – Long-term US Treasury bonds
	•	GLD – Gold

An optional international equity ETF (VXUS) can be added to the universe.

Performance evaluation

The strategy is evaluated against SPY as the benchmark.

Key metrics reported in the backtest include:
	•	CAGR
	•	Annualized volatility
	•	Sharpe ratio
	•	Maximum drawdown
	•	Best and worst month
	•	Monthly hit ratio
	•	Correlation to the benchmark

The project also tracks portfolio turnover, which provides an estimate of how frequently the strategy trades.

Outputs

Running the script generates:
	•	Portfolio equity curve vs benchmark
	•	Drawdown chart
	•	Portfolio allocation over time
	•	Monthly turnover statistics

The following data files are also exported:
	•	portfolio_daily.csv – daily portfolio returns and values
	•	weights_monthly.csv – portfolio weights at each rebalance
	•	metrics_summary.csv – summary performance metrics

Running the project

Install the required packages:

pip install pandas numpy matplotlib yfinance

then run: python portfolio_backtest.py
The script downloads price data, computes signals, performs the backtest, and saves the charts and output files.

NOTE!!! This project is intended as a portfolio analytics project and a demonstration of systematic allocation techniques.
It does not include transaction costs, slippage modeling or live execution.
