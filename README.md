# SIG Predictions Cup bot

I built this Python bot for Susquehanna's simulated prediction-market competition. It traded election contracts on the contest exchange and used public Kalshi quotes as a reference, not as a second execution venue. The contest used simulated SUSQies; these are not real-money trading returns.

## What happened

**The overnight experiment showed why apparent arbitrage isn't enough.** My initial approach combined paired-price checks and passive quoting. The Oct 5 local account history records equity as low as **98,367.65 SUSQies**, versus 100,000 in starting capital. That is an account-value snapshot, not a trade-by-trade attribution. The run notes attribute about **1,200 SUSQies of loss** to passive quoting churn and flag a flawed paired-YES assumption: if a third candidate can win, both legs can lose. The validated complementary cases had little capacity or payoff. A gap is not an arbitrage until the payoff is locked across all settlement states and both legs can be filled at the prices assumed.

**Timing mattered more than the sophistication of the late bot.** The competition opened Oct 1; I started Oct 4. The recorded opening tape showed a heavily favored Rhode Island Senate outcome trade as low as **0.005** and near **0.96** later that day. That kind of opening dislocation is very different from earning a few cents per contract after a market reprices. The largest gains were consistent with sizeable early directional positions. Public trade data did not identify whose orders those were, so that is an interpretation of the tape and leaderboard, not a reconstruction of the winners' accounts.

**The pivot and final result.** After disabling passive quoting and paired-YES experiments, I used Kalshi quotes to find comparable contracts that looked mispriced on the contest exchange. I finished with **116,514 SUSQies**, up **16.51%** from the tournament’s 100,000 starting balance. The portfolio dashboard showed **+18.1%** over its displayed chart period.

## Final implementation

- `run.py`, `bot.py`, `config.py`: entry point, polling and reconciliation, reference-driven entries and exits, position caps, rotation, and a separate scheduled election-night mode.
- `reference.py`: maps comparable races and reads fresh Kalshi bids/asks. Locked and differently settled markets are handled separately; Senate control was excluded from the final reference strategy because the venue definitions differed.
- `adapter.py`, `execution.py`: order-book and portfolio interfaces, order batching and expiries, and trading utilities. Venue authentication comes from the environment and is not included.
- `strategy.py`, `research.py`, `signals.py`: modules imported by the final implementation. The passive and research-driven strategies are not enabled by the final entry point; the latter was explored without a usable information feed.
- `dashboard.py`: independent, read-only status page. Credentials and raw account logs are not included.
- `test_night.py`: fake-exchange checks for the final batch, risk-limit and election-night paths. Run this offline, after installing `requirements.txt`, rather than running the live contest entry point.
