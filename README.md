execution-analysis

Measuring what trading execution actually costs, tick by tick.

A trader's P&L report shows the result. It does not show how much of that result was lost to spread, slippage and bad timing, because measuring that requires reconstructing the order book at the millisecond each trade was filled.

This toolkit does exactly that. It reads a raw trade history from any broker, crosses every fill against tick data, and quantifies the gap between the price you got and the price that was available.

What it found

Run against a real 396-trade account over 58 million ticks, spread alone consumed 20.6% of everything the account had won. Just over half of that was avoidable by switching from market to limit orders. The worst execution hour showed spread at 4.9x its normal level, and one instrument cost 3.7x in spread what it returned.

I built this to understand my own losses. The assumption was that the analysis was wrong. The data said the analysis was roughly a coin flip either way, and that the money was going somewhere else entirely.

How it works

The pipeline starts with lector.py, which parses trade history from any broker layout — MT4, MT5, CSV or Excel. ejecucion.py takes each fill and crosses it against tick data, computing the spread paid, slippage versus the available price, and a counterfactual comparing market orders against limit orders.

From there, diagnostico.py breaks down costs by duration, size, hour and instrument, and runs Monte Carlo resampling over the account's real return distribution (4,000 iterations) to estimate ruin probability without assuming a win rate. informe.py formats the output into a structured report.

The backtesting side has its own stack. bt_core.py is the core engine. estrategias.py defines the rule sets. backtest_niveles.py tests entries at volume profile levels, and backtest_niveles_ticks.py does the same thing resolved tick by tick instead of on candles — a distinction that matters, because a strategy showing 77% hit rate on candles dropped to 53.6% on ticks. backtest_calendario.py filters by economic calendar events, and edge_test.py tests statistical edge against random baselines with out-of-sample splits.

Three smaller modules round it out: exportar_ticks.py pulls tick data from MetaTrader 5, costes_cripto.py adapts the execution cost analysis for crypto pairs, and swap_posiciones.py quantifies overnight swap and carry costs.

~3,700 lines of Python. Input is a trade history plus tick data. Output is a report.

Method notes

The analysis makes three choices that matter:

Ticks, not candles. Exit logic resolved on 5-minute candles inflates results badly. In testing, a strategy showing 77% hit rate on candles dropped to 53.6% when the same trades were resolved tick by tick, because within a single candle you cannot know whether the target or the stop was touched first.

Resampling, not assumptions. Ruin probability comes from resampling the account's own return distribution 4,000 times, not from assuming a win rate.

A random baseline. Any rule tested is compared against equivalent random entries, with periods split in half. Of several thousand configurations tested across six instruments, almost none survived both the random baseline and out-of-sample validation, which is itself the useful finding.

Tests
bash
python test_bt.py           # Core backtesting engine
python test_niveles.py      # Volume level backtests
python test_calendario.py   # Calendar-filtered backtests
python test_reversion.py    # Mean reversion tests
python test_sintetico.py    # Synthetic data validation
Stack

Python · pandas · numpy · pyarrow · MetaTrader5 · matplotlib · reportlab

Why it exists

I built this to understand my own losses. The assumption was that the analysis was wrong. The data said the analysis was roughly a coin flip either way, and that the money was going somewhere else entirely: into how trades were entered and how long they were held.

That is a measurable problem, and measuring it is what this repository does.

Related

Diversifica — Live CFD trading dashboard and quantitative trading infrastructure

