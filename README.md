# RegimeShift — HMM Market-Regime Detection & Tactical Asset Allocation

Detects the market's hidden "mood" — **Bull / Bear / Crisis** — from NSE equity, gold,
and bond data using a Gaussian Hidden Markov Model, then rebalances a 3-asset portfolio
to a regime-specific mean-variance optimum (via `cvxpy`), validated with walk-forward
splits and explicit transaction costs. Benchmarked against static 60/40 and equal-weight
portfolios.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate      # or conda, etc.
pip install -r requirements.txt
jupyter notebook RegimeShift.ipynb                      # run all cells top to bottom
```

The notebook pulls data via `yfinance` — it needs network access to Yahoo Finance. If
that fails (offline, rate-limited, a delisted/renamed ticker), `regime_shift.py`
prints a warning and falls back to a synthetic dataset so the pipeline still runs; this
fallback exists purely for offline development/testing and should **not** be used to
generate the results you actually report.

## Project layout

```
RegimeShift.ipynb    notebook version of the full pipeline, runs top to bottom
regime_shift.py      same pipeline as a standalone script (python regime_shift.py)
requirements.txt
```

`regime_shift.py` covers, in order: data download/alignment, feature engineering,
per-fold HMM fit/predict with vol-based Bull/Bear/Crisis labeling, the cvxpy
regime-conditional optimizer, the walk-forward backtest with transaction costs and
static benchmarks, and the Sharpe/Sortino/drawdown/Calmar/turnover metrics. Running it
directly (`python regime_shift.py`) saves `regime_overlay.png`, `equity_curves.png`,
and `portfolio_weights.png` to the working directory and prints the summary table.

## Asset universe

| Role   | Ticker            | Notes                                          |
|--------|-------------------|-------------------------------------------------|
| Equity | `^NSEI`           | Nifty 50                                        |
| Gold   | `GOLDBEES.NS`     | Nippon India ETF Gold BeES                      |
| Bonds  | `GILT5YBEES.NS`   | Nippon India ETF Nifty 5yr Benchmark G-Sec       |
| Vol    | `^INDIAVIX`       | India VIX — feature only, not traded            |

Change tickers in the `CONFIG` dict in `regime_shift.py` if any of these are renamed/delisted by
the time you run this.

## Key design decisions

**Why a 3-state HMM?** Matches the Bull/Bear/Crisis framing directly. More states let the
model fit noise rather than economically distinct regimes, given a handful of daily
features and a few thousand observations; `covariance_type="diag"` is used for the same
reason (fewer parameters than `"full"`, less overfitting risk).

**Why these features?** Price *level* can't separate a calm grind-up from a crash-and-
recover that ends at the same price. Momentum (5/21/63-day) captures direction;
realized volatility (21/63-day) and India VIX (level + 21-day change) capture the
uncertainty dimension that most reliably flags Crisis regimes in practice.

**Regime → optimization mapping.** All three regimes solve the same convex program
(`maximize μᵀw − γ·wᵀΣw`, long-only, weights sum to 1) — only the risk-aversion `γ` and
per-asset weight caps change by regime (low `γ` / generous equity cap in Bull, high `γ` /
tight equity cap in Crisis). Using one consistent formulation instead of switching
objective *families* per regime keeps the comparison meaningful — it's asking "how much
risk to take", not solving unrelated problems in different states.

## No-lookahead safeguards (the actual point of this project)

The project brief calls this out as the hard part, so here's exactly where each fix
lives in the code:

1. **Expanding-window walk-forward folds** — the HMM is refit from scratch on every
   fold's training slice only (`fit_fold`), never on the full dataset.
   (`expanding_walk_forward_splits`)
2. **Train-only feature scaling** — z-score mean/std are computed from the fold's
   training rows only and reused (never recomputed) on the test rows.
   (`fit_fold` / `predict_fold`)
3. **Expanding-prefix Viterbi decoding** — a test day `t`'s regime label is decoded
   using the fold's training-fitted model plus test observations *up to and including
   day `t`* only, never later test days. Decoding the entire test window in one
   `.predict()` call would let Viterbi's whole-sequence smoothing use day `t+5` to help
   label day `t` — a subtler version of the "centered rolling window" leak the brief
   warns about. (`_decode_expanding_prefix`)
4. **Regime-conditional μ/Σ for the optimizer** are estimated purely from that fold's
   training returns, split by the (training-only) regime labels — test-fold returns
   never touch the optimizer's inputs. (`_regime_conditional_moments`)
5. **Benchmarks evaluated on the identical out-of-sample window** as the regime
   strategy, with the same transaction-cost treatment, so no comparison is flattered by
   a mismatched period.

## Transaction costs & turnover

A one-way cost (default 7.5 bps, configurable in the notebook, within the 5–10 bps
range) is charged on turnover (`Σ|Δw|/2`) every time the detected regime changes and the
portfolio actually rebalances. The results section reports both **gross** and **net**
performance side by side, plus average turnover per strategy, specifically so a strategy
that looks good gross but flips regimes too often is visible rather than hidden.

## Metrics reported

Annualized return/vol, Sharpe, Sortino, max drawdown, Calmar ratio, average turnover —
for the regime strategy (gross and net of costs) and both benchmarks, all over the same
out-of-sample walk-forward period.

## Known limitations

- Three ETF/index proxies is a simplification of the full NSE + gold + bond universe.
- Early walk-forward folds have limited history to estimate Crisis-regime statistics
  from (crises are rare by construction); the backtest falls back to full-training
  moments when a regime has too few training observations in a given fold.
- Regime relabeling (state index → Bull/Bear/Crisis) uses average realized volatility
  per state within each fold's training data — a common and interpretable heuristic, but
  not the only valid one.
