# Time Series Forecasting: From Statistics to Deep Learning

A beginner-friendly article series that teaches time series forecasting step by step, from "what is a time series?" all the way to deep learning and foundation models.

The series is written for learners who have already studied machine learning and deep learning, and now want to apply them to one of the most common problems in industry: **predicting what happens next**.

---

## What this series covers

The series has **18 articles in two parts**.

**Part 1: Statistical forecasting (Articles 1–12)**
We start with the foundations: what time series data is, how to handle and clean it in pandas, and how to explore it and pull it apart into trend, seasonality and noise. Then we learn to judge a forecast properly before building the classic models used in industry every day: exponential smoothing, AR, MA, ARMA, ARIMA and SARIMA(X). Part 1 ends with an end-to-end project.

**Part 2: Machine learning and deep learning forecasting (Articles 13–18)**
We turn forecasting into a supervised learning problem (lags, rolling features, LightGBM), build an LSTM/GRU forecaster from scratch in PyTorch, and then move on to modern models: N-BEATS, N-HiTS, DLinear, TFT, TiDE, and zero-shot foundation models like Chronos-2 and TimesFM. Part 2 ends with a project comparing all of them under the same backtest.

The series covers the most-used **80% of time series forecasting**, the parts you will actually use at work, without getting buried in heavy theory.

---

## Why every ML Engineer should learn this

- **Forecasting is everywhere.** Stock levels, sales, electricity demand, server capacity, call-centre staffing, delivery times, cash flow. A big share of real business ML is "how much / how many, and when?"
- **Time series breaks the rules you learned in ML.** Rows are not independent, so a random train/test split quietly leaks the future and gives you scores that look great in testing and fail in real life. Knowing how to split, clean and validate data that has a time order is a core skill, not a niche one.
- **Simple models are hard to beat.** In forecasting, a well-tuned ARIMA or exponential smoothing model often beats a fancy neural network. A good engineer knows the baselines, knows when deep learning is worth it, and can prove it with a fair backtest.
- **It's central to production ML and MLOps.** Data arrives continuously, so forecasting systems need data checks, regular retraining, backtesting and monitoring for drift. The habits this series builds (health checks, "never peek at the future", backtesting) are the same ones used in production pipelines.
- **It comes up in interviews.** Questions about data leakage, stationarity, ARIMA, evaluating forecasts and choosing models appear often in Data Science and ML Engineer interviews.

---

## How the articles are written

- **Plain English.** No prior time series knowledge is assumed. Every idea is explained with everyday examples and analogies.
- **One running story.** Ravi's chai stall (daily sales with weekly and yearly patterns) and the classic Mauna Loa CO2 dataset carry through the series, so each article builds on the last.
- **Real, runnable code.** Every snippet has been run, and every output and plot shown in an article comes from that exact code. All datasets are either built into the libraries or created by code in the article, so you don't need to download anything.
- **The golden rule everywhere.** Each article checks its tools against one question: *does this use information from the future?*
- **Every article ends with** a summary, common beginner mistakes, a short self-check quiz, and a link to what comes next.

---

## Prerequisites

- Python and basic pandas (what a DataFrame is)
- Machine learning fundamentals (train/test split, regression, evaluation)
- Deep learning and PyTorch basics (needed for Part 2)

## Tools used

| Part | Libraries |
|---|---|
| Part 1 (Articles 1–12) | `pandas`, `numpy`, `matplotlib`, `statsmodels` |
| Part 2 (Articles 13–18) | `darts`, `lightgbm`, `pytorch` |

```bash
pip install statsmodels pandas matplotlib numpy
```

---

## Article roadmap

### Part 1: Statistical forecasting

| # | Article | What it covers | Link |
|---|---|---|---|
| 1 | What Is Time Series Data? | Timestamps and values, why order matters, frequency and lags, trend/seasonality/cycles/noise, autocorrelation ("memory"), the parts of a forecast, and the golden rule: never split time series at random | [Read](https://shikharkumar13.github.io/Time-Series-Forecasting/1-what-is-time-series-data.html) |
| 2 | Handling Time Series in Pandas | Turning text into real dates (and the day-first trap), DatetimeIndex, selecting by date, frequency and `asfreq`, resampling up and down, `shift`, `diff`, `rolling` and `expanding` | [Read](https://shikharkumar13.github.io/Time-Series-Forecasting/2-handling-time-series-in-pandas.html) |
| 3 | Cleaning Time Series Data | A health check for any series, duplicate dates, finding missing dates, why not to delete rows, ffill vs interpolation vs seasonal fill, spotting outliers with a rolling median, mistakes vs real events, cleaning without leaking the future | [Read](https://shikharkumar13.github.io/Time-Series-Forecasting/3-cleaning-time-series-data.html) |
| 4 | Exploring and Decomposing a Series | Seasonal plots, box plots by month and weekday, lag plots, additive vs multiplicative patterns, classical decomposition and STL | [Read](https://shikharkumar13.github.io/Time-Series-Forecasting/4-exploring-and-decomposing.html) |
| 5 | Stationarity and Transformations | What stationarity means and why models need it, the ADF and KPSS tests, log and Box-Cox transforms, differencing and seasonal differencing, reversing transforms | Coming soon |
| 6 | Autocorrelation: ACF and PACF | Reading ACF and PACF plots, white noise, the Ljung-Box test, and how these plots guide model choice | Coming soon |
| 7 | Baselines and How to Judge a Forecast | Naive, seasonal naive, mean and drift forecasts; MAE, RMSE, MAPE and MASE; time-based splits, backtesting (rolling origin), residual checks and prediction intervals | Coming soon |
| 8 | Exponential Smoothing | Simple exponential smoothing, Holt's trend method (and damped trend), Holt-Winters seasonal methods, and automatic ETS | Coming soon |
| 9 | AR, MA and ARMA | The ideas behind autoregressive and moving-average models, and picking their orders from ACF/PACF | Coming soon |
| 10 | ARIMA | Adding differencing, the Box-Jenkins workflow, choosing models with AIC, automatic ARIMA, residual diagnostics | Coming soon |
| 11 | SARIMA and SARIMAX | Seasonal ARIMA orders, and adding helper variables such as holidays, weather and promotions | Coming soon |
| 12 | Part 1 Project | One dataset end to end: clean, explore, build baselines, compare ETS and SARIMA(X) with a backtest, choose and explain the final model | Coming soon |

### Part 2: Machine learning and deep learning forecasting

| # | Article | What it covers | Link |
|---|---|---|---|
| 13 | Forecasting as Supervised Learning | Sliding windows, lag/rolling/calendar features, scaling without leakage, recursive vs direct multi-step forecasting, a LightGBM forecaster with Darts | Coming soon |
| 14 | LSTM/GRU Forecaster in PyTorch | Building a window dataset and DataLoader, a multi-step output head and training loop from scratch, then the same model in a few lines with Darts | Coming soon |
| 15 | Global Models: N-BEATS, N-HiTS and DLinear | Training one model across many series, and why the simple DLinear is a must-try baseline | Coming soon |
| 16 | TFT and TiDE | Past vs known-future covariates, multi-horizon output, quantile loss for probabilistic forecasts, a heavy model (TFT) vs a light one (TiDE) | Coming soon |
| 17 | Foundation Models: Zero-Shot Forecasting | Forecasting with Chronos-2 and TimesFM without training, and when zero-shot is enough vs when a trained or classical model wins | Coming soon |
| 18 | Part 2 Project | Statistical vs LightGBM vs neural vs foundation models under one backtest, how to choose, and notes on monitoring and retraining in production | Coming soon |

---

## How to use this series

1. Read the articles **in order**. Each one builds on the data, code and ideas from the one before.
2. **Run the code yourself** in a Jupyter notebook as you read. Change the values and see what happens; every article has "Try it yourself" prompts.
3. Answer the **quiz at the end** of each article before moving on.

---

## What's deliberately left out

To keep the series light and practical, it skips topics most beginners won't need on day one: GARCH and volatility models, VAR and cointegration, Kalman filters and state-space theory, spectral analysis, hierarchical forecast reconciliation, intermittent-demand methods (Croston), and the wider family of research Transformers (Informer, Autoformer and similar). Once you finish the series, you'll have the foundation to pick any of these up.

---

**Happy forecasting!** If you find the series useful, consider giving the repo a ⭐ and sharing it with someone who is learning ML.
