# Stock price predictor (LSTM)

An early machine learning project, built in late 2024 and early 2025: a PyTorch LSTM that learns from a stock's
daily closing prices and predicts the next trading day's close.

Despite the repo name, it makes **no buy or sell decisions**. It only predicts prices.

## How it works

- **Data:** daily closes from Yahoo Finance (`yfinance`), 2012 onward, stored in SQLite.
- **Model:** a single-layer LSTM (hidden size 64) in PyTorch, fed 60-day windows of min-max scaled prices.
  Trained for 80 epochs with Adam (lr 0.01), a step learning-rate schedule, and MSE loss, on an 80/20
  train/test split.
- **`ActualBots/First-Tri-Bot.py`** predicts the next day (NKE by default) and plots predictions against actual prices.
- **`ActualBots/Second-Tri-Bot.py`** rolls the model forward several days (AAPL by default), e.g. Friday to Monday.
- **`Values/`** logs repeated runs, and `avgValues.py` averages them. `Tables/` holds result screenshots.
- `TestBot/` and `Test_Code/` are earlier experiments.

## Run it

```bash
pip install torch yfinance pandas numpy scikit-learn matplotlib
python ActualBots/First-Tri-Bot.py
```

## What I'd do differently now

The "accuracy" the scripts print is `100 - |percent error|` on a single day's prediction, which looks
impressive for any stock price and says little about whether the model is useful. The scaler is also fit on
the full series before the train/test split, which leaks test data into training. A proper evaluation would
fit the scaler on training data only and compare directional accuracy against a "tomorrow equals today"
baseline.
