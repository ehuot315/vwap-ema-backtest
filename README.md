# Does a Viral VWAP/EMA Day-Trading Strategy Have an Edge?

A backtest of a VWAP + 9 EMA "reclaim" strategy popularized on social media,
run on 11 years of SPY 5-minute bars (January 2016 to December 2026).

**Result: no edge.** The strategy lost money after costs, was roughly breakeven
before costs, and its entries performed no better than random entry times.

## Key results

| | In-sample (2016–2022) | Out-of-sample (2023–2026) |
|---|---|---|
| Trades | 2,173 | 1,240 |
| Win rate | 31.5% | 33.4% |
| Average R per trade, net | -0.166 | -0.061 |
| 95% bootstrap interval | -0.223 to -0.111 | -0.136 to 0.019 |
| Average R per trade, gross | -0.076 | -0.015 |
| Average cost per trade (R) | 0.090 | 0.046 |
| Total R | -360.5 | -75.5 |
| Max drawdown (R) | 388.5 | 107.2 |
| Sharpe (daily R, annualized) | -2.12 | -0.77 |
| Random-entry runs doing as well or better | 94% | 52% |

R is profit or loss as a multiple of the amount risked on the trade.
A 2:1 target needs a 33.3% win rate to break even before costs.

![Out-of-sample results](results_out_of_sample.png)

## Strategy rules as tested

- **Direction:** long only when the last completed hourly close is above the
  hourly 9 EMA, short only when below.
- **Entry:** a bar closes back above both session VWAP and the 9 EMA after a
  close below both within the previous 6 bars (reverse for shorts).
  Signals use 5-minute bars until 11:00 ET and 15-minute bars after.
- **Fill:** open of the next 5-minute bar. No entries after 15:00 ET.
- **Stop:** $0.02 beyond the far side of the VWAP/EMA band at the signal bar.
- **Target:** 2x the risk. Positions still open are closed at 15:55 ET.
- **Costs:** $0.02 per share round trip. One position at a time.

## Methodology

- **Data:** SPY 5-minute bars, regular session only, consolidated (SIP) feed
  via the Alpaca Market Data API.
- **No look-ahead:** signals use completed bars only and fill on the next bar.
  If stop and target fall in the same bar, the stop is assumed to hit first.
- **Out-of-sample split:** all rules and parameters were fixed before the
  2023–2026 data was evaluated.
- **Random-entry baseline:** 500 Monte Carlo runs with the same trade count,
  sides, stop distances, exit logic, and costs, but random entry times.
- **Confidence intervals:** bootstrap with 2,000 resamples of per-trade R.
- **Sensitivity:** 24 combinations of EMA length (5 to 20) and reward-to-risk
  (1.0 to 3.0), in-sample only.

## Findings

1. **No edge before costs.** Gross average R was -0.076 in-sample and -0.015
   out-of-sample.
2. **Costs decide the outcome.** They account for 0.090 R per trade in-sample
   and 0.046 R out-of-sample.
3. **Entries are no better than random.** Out-of-sample, 52% of random-entry
   runs matched or beat the strategy; in-sample, 94% did.
4. **Not parameter-dependent.** All 24 configurations had negative expectancy
   (-0.104 to -0.172 R).
5. **The 11:00 timeframe switch did not help.** 5-minute signals all day
   averaged -0.135 R in-sample, versus -0.166 R with the switch.

## Limitations

- Tests one mechanical interpretation of a discretionary strategy; the trend
  filter, stop placement, and 2R target are my own specifications.
- SPY shares only. The original idea uses options, which carry wider spreads
  and time decay not modeled here.
- Flat per-share cost, which weighs more heavily when the share price is lower.
- 5-minute bar resolution: intrabar price paths are unknown.

## Run it

1. `pip install numpy pandas matplotlib pyarrow yfinance alpaca-py`
2. Set `ALPACA_KEY` and `ALPACA_SECRET` as environment variables.
3. `python vwap_ema_study.py`

Without keys, the script falls back to one month of Yahoo Finance data as a
smoke test.
