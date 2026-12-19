import logging
import sys

from adapter import SuperMarketClient
from bot import TradingBot
from config import Config
from reference import KalshiReference
from strategy import MarketPricedMarketMaker


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    cfg = Config.from_env()
    client = SuperMarketClient(cfg.api_key, cfg.base_url)

    strategy = MarketPricedMarketMaker(
        underlying_initial_state=[],
        option_initial_state=[],
        cash_balance=cfg.start_cash,
    )

    # Fair values come from Kalshi. The Claude research agent is off: it
    # had no data feed, so its estimates were noise.
    reference = KalshiReference(max_spread=cfg.ref_max_spread,
                                ttl_seconds=cfg.ref_refresh_seconds)

    bot = TradingBot(cfg, client, strategy, reference=reference)
    bot.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())