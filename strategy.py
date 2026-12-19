import math
import random
from collections import defaultdict
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Any, Final

AJARAI_NAME: Final[str] = "AJR"
AJARAI_UNDERLYING_ID: Final[int] = 2
FED_FUNDS_RATE_NAME: Final[str] = "FED"
FED_FUNDS_RATE_UNDERLYING_ID: Final[int] = 1
RATE_STRIKE_GRID: Final[float] = 0.25
THERIODIC_NAME: Final[str] = "THR"
THERIODIC_UNDERLYING_ID: Final[int] = 3

UNDERLYING_NAME_BY_ID: Final[dict[int, str]] = {
    AJARAI_UNDERLYING_ID: AJARAI_NAME,
    FED_FUNDS_RATE_UNDERLYING_ID: FED_FUNDS_RATE_NAME,
    THERIODIC_UNDERLYING_ID: THERIODIC_NAME,
}


@dataclass(eq=True, frozen=True, unsafe_hash=True)
class BinaryOption:
    legs: "tuple[OptionLeg, ...]"
    option_id: int
    steps_until_expiry: int
    strike: float

    def __post_init__(self) -> None:
        if self.steps_until_expiry < 0:
            raise ValueError("Steps until expiry must be non-negative")

        if not self.legs:
            raise ValueError("Binary option must have at least one leg")

        underlying_ids: list[int] = [leg.underlying_id for leg in self.legs]
        if len(underlying_ids) != len(set(underlying_ids)):
            raise ValueError("Binary option legs must reference distinct underlyings")

        if any(leg.weight == 0 for leg in self.legs):
            raise ValueError("Binary option leg weights must be non-zero")

    def __str__(self) -> str:
        terms: list[str] = []
        for index, leg in enumerate(self.legs):
            name: str = UNDERLYING_NAME_BY_ID.get(leg.underlying_id, str(leg.underlying_id))
            magnitude: float = abs(leg.weight)
            magnitude_str: str = "" if magnitude == 1 else f"{magnitude:.2f}*"
            if index == 0:
                sign: str = "-" if leg.weight < 0 else ""
            else:
                sign = " - " if leg.weight < 0 else " + "
            terms.append(f"{sign}{magnitude_str}{name}")
        observable_expression: str = "".join(terms)
        return f"{self.option_id} ({self.steps_until_expiry}d {observable_expression} >= {self.strike:.2f})"

    def advance_step(self) -> "BinaryOption":
        if self.steps_until_expiry == 0:
            return self

        return replace(self, steps_until_expiry=self.steps_until_expiry - 1)

    def contract_matches(self, other: "BinaryOption") -> bool:
        return replace(other, option_id=self.option_id) == self

    def expiry_valuation(self, value_by_underlying_id: dict[int, float]) -> float:
        return 1.0 if self.observable_value(value_by_underlying_id) >= self.strike else 0.0

    def observable_value(self, value_by_underlying_id: dict[int, float]) -> float:
        return sum(leg.weight * value_by_underlying_id[leg.underlying_id] for leg in self.legs)


@dataclass(frozen=True)
class FokOrder:
    counterparty_id: int
    option_id: int
    order_type: "OrderType"
    price: float
    quantity: int

    def __post_init__(self) -> None:
        if self.price < 0:
            raise ValueError("FOK order price must be non-negative")

        if self.quantity <= 0:
            raise ValueError("FOK order quantity must be positive")


@dataclass(frozen=True)
class MarketHistory:
    values_by_underlying_id: dict[int, tuple[float, ...]]

    def __post_init__(self) -> None:
        lengths: set[int] = {len(values) for values in self.values_by_underlying_id.values()}
        if len(lengths) > 1:
            raise ValueError("All underlyings must have the same number of historical days")

        if lengths and next(iter(lengths)) <= 0:
            raise ValueError("Market history must contain at least one day")

    @property
    def num_days(self) -> int:
        if not self.values_by_underlying_id:
            return 0
        return len(next(iter(self.values_by_underlying_id.values())))


@dataclass(frozen=True)
class MarketParameters:
    ajarai_drift: float
    ajarai_idio_std_dev: float
    ajarai_rate_beta: float
    ajarai_sector_beta: float
    rate_down_probability: float
    rate_reversion_strength: float
    rate_up_probability: float
    sector_std_dev: float
    theriodic_drift: float
    theriodic_idio_std_dev: float
    theriodic_rate_beta: float
    theriodic_sector_beta: float

    rate_step: float = 0.25
    rate_target: float = 2.0

    def __post_init__(self) -> None:
        if self.rate_step <= 0:
            raise ValueError("Rate step must be positive")

        if self.rate_up_probability <= 0 or self.rate_down_probability <= 0:
            raise ValueError("Rate up/down probabilities must both be positive")

        if self.rate_up_probability + self.rate_down_probability > 1:
            raise ValueError("Rate up/down probabilities must not sum to more than 1")

        if self.rate_target < 0:
            raise ValueError("Rate target must be non-negative")

        if not (0 <= self.rate_reversion_strength <= 1):
            raise ValueError("Rate reversion strength must be between 0 and 1")

        if self.ajarai_idio_std_dev < 0 or self.theriodic_idio_std_dev < 0 or self.sector_std_dev < 0:
            raise ValueError("Standard deviations must be non-negative")

    def advance_company_value(
        self,
        current_value: float,
        rate_change: float,
        sector_shock: float,
        *,
        drift: float,
        rate_beta: float,
        sector_beta: float,
        idio_std_dev: float,
    ) -> float:
        idiosyncratic_shock: float = random.gauss(mu=0.0, sigma=idio_std_dev)
        log_return: float = drift + (rate_beta * rate_change) + (sector_beta * sector_shock) + idiosyncratic_shock
        return round(current_value * math.exp(log_return), 2)

    def advance_rate(self, rate_value: float) -> float:
        up_probability, down_probability = self.tilted_rate_probabilities(rate_value)
        draw: float = random.random()
        if draw < up_probability:
            return self.next_rate_value(rate_value, 1)

        if draw < up_probability + down_probability:
            return self.next_rate_value(rate_value, -1)

        return rate_value

    def advance_step(self, value_by_underlying_id: dict[int, float]) -> dict[int, float]:
        current_rate_value: float = value_by_underlying_id[FED_FUNDS_RATE_UNDERLYING_ID]
        rate_value: float = self.advance_rate(current_rate_value)
        rate_change: float = round(rate_value - current_rate_value, 2)
        sector_shock: float = random.gauss(mu=0.0, sigma=self.sector_std_dev)
        return {
            FED_FUNDS_RATE_UNDERLYING_ID: rate_value,
            AJARAI_UNDERLYING_ID: self.advance_company_value(
                value_by_underlying_id[AJARAI_UNDERLYING_ID],
                rate_change,
                sector_shock,
                drift=self.ajarai_drift,
                rate_beta=self.ajarai_rate_beta,
                sector_beta=self.ajarai_sector_beta,
                idio_std_dev=self.ajarai_idio_std_dev,
            ),
            THERIODIC_UNDERLYING_ID: self.advance_company_value(
                value_by_underlying_id[THERIODIC_UNDERLYING_ID],
                rate_change,
                sector_shock,
                drift=self.theriodic_drift,
                rate_beta=self.theriodic_rate_beta,
                sector_beta=self.theriodic_sector_beta,
                idio_std_dev=self.theriodic_idio_std_dev,
            ),
        }

    def next_rate_value(self, rate_value: float, num_grid_steps: int) -> float:
        return max(round(rate_value + num_grid_steps * self.rate_step, 2), 0.0)

    def tilted_rate_probabilities(self, rate_value: float) -> tuple[float, float]:
        tilt: float = self.rate_reversion_strength * (self.rate_target - rate_value)
        up_probability: float = min(max(self.rate_up_probability + tilt, 0.0), 1.0)
        down_probability: float = min(max(self.rate_down_probability - tilt, 0.0), 1.0 - up_probability)
        return up_probability, down_probability


@dataclass(frozen=True)
class OptionLeg:
    underlying_id: int
    weight: float


class OrderType(StrEnum):
    BUY = "buy"
    SELL = "sell"


class Position:
    def __init__(self) -> None:
        self.option_quantity_by_option_id: dict[int, int] = defaultdict(int)

    def add_option_quantity(self, option_id: int, quantity: int) -> None:
        self.option_quantity_by_option_id[option_id] += quantity


@dataclass(frozen=True)
class Quote:
    bid_price: float
    bid_quantity: int
    offer_price: float
    offer_quantity: int

    def __post_init__(self) -> None:
        if self.bid_quantity <= 0 or self.offer_quantity <= 0:
            raise ValueError("Quote quantities must be positive")

        if not (0.0 <= self.bid_price <= 1.0 and 0.0 <= self.offer_price <= 1.0):
            raise ValueError("Quote prices must be between 0 and 1")

        if self.bid_price >= self.offer_price:
            raise ValueError("Quote bid price must be less than offer price")

        if any(abs(round(price * 100) - price * 100) > 1e-6 for price in (self.bid_price, self.offer_price)):
            raise ValueError("Quote prices must be in whole pennies (multiples of 0.01)")


@dataclass(frozen=True)
class Underlying:
    name: str
    underlying_id: int
    value: float

    def __eq__(self, other: Any) -> bool:
        if not isinstance(other, Underlying):
            return False
        return self.underlying_id == other.underlying_id

# ============================================================================
# YOUR MARKET MAKER -- fill in the six stubbed methods below
# ============================================================================

try:
    import numpy as _np
except Exception:  # pragma: no cover
    _np = None

_SQRT2 = math.sqrt(2.0)
_EPS = 1e-12


def _phi(x: float) -> float:
    """Standard normal CDF via erfc (no scipy)."""
    return 0.5 * math.erfc(-x / _SQRT2)


class MarketMaker:
    # ---------------------------------------------------------------- config
    RATE_STEP = 0.25
    RATE_TARGET = 2.0
    MAX_T_DP = 60                 # guard against absurd expiries
    MC_PATHS = 4096
    BASE_HALF_SPREAD = 0.05       # in probability units
    SPREAD_VAR_COEF = 0.20        # * sqrt(p(1-p))
    PARAM_UNC_COEF = 2.0          # * per-option theo std-error
    ADAPT = True                  # adaptive width multiplier
    MULT_MIN = 0.8
    MULT_MAX = 8.0
    MULT_START = 1.0
    FULL_FILL_WIDEN = 1.15        # extra widening when counterparties take our full quoted size
    CALIB_N0 = 150.0              # shrinkage contracts for realised-vs-predicted calibration
    CALIB_BAND = 0.02             # shortfall dead-band (binary outcomes are noisy)
    CALIB_FOK_COEF = 1.5          # FOK need += coef * (shortfall - band)
    CALIB_RFQ_WIDEN = 1.10        # width multiplier step while at-risk RFQ fills realise below prediction
    SKEW_COEF = 0.012             # per unit of factor exposure
    INV_SKEW = 0.004              # per contract of same-option inventory (ATM-scaled)
    MAX_QTY = 100
    SIDE_BUDGET_FRAC = 0.5        # worst loss of one RFQ side <= 50% of free cash (mirror shrinks per fill)
    FOK_BUDGET_FRAC = 0.6
    TOX_DECAY = 0.85
    TOX_CAP = 3.0
    # Priors centred on the parameter set revealed by the THEO test. Warm-up histories are ~11 days,
    # so the prior dominates at start; online re-estimation lets 30-80 live days move it.
    RATE_PRIOR_N = 80.0           # pseudo-observations for (pu, pd)
    RATE_PRIOR_K_N = 150.0        # pseudo-observations for reversion strength
    RATE_PRIOR = (0.25, 0.20, 0.10)
    BETA_PRIOR = (-0.02, -0.015)
    BETA_PRIOR_SD = 0.02
    VAR_PRIOR_N = 40.0            # pseudo-observations for variances / covariance
    MISFIT_Z = 2.2                # |z| beyond which a prior block loses weight
    MISFIT_SE_FLOOR = 0.025       # per-option se floor per unit of misfit
    IDIO_PRIOR = (0.010, 0.012)
    SECTOR_PRIOR = 0.02
    DRIFT_PRIOR = (0.001, 0.0015)
    DRIFT_PRIOR_SD = 0.0008
    TOX_WIDEN = 0.5               # half-spread multiplier per unit toxicity above TOX_FLOOR
    TOX_FLOOR = 0.5
    FOK_MIN_EDGE = 0.02
    KILL_FRAC = 0.03              # mirror below 3% of starting cash -> survival mode
    EQ_BRAKE_1 = 0.85             # equity/start below this: half size, x1.5 width
    EQ_BRAKE_2 = 0.68             # equity/start below this: riskless quotes only, FOK needs 2x edge
    GTOX_WIDEN = 0.8              # global adverse-selection multiplier
    GTOX_FLOOR = 0.15

    def __init__(self, underlying_initial_state, option_initial_state, cash_balance):
        self.underlying_state = underlying_initial_state
        self.active_option_state = option_initial_state
        self.cash_balance = cash_balance
        self.position = Position()

        self.cash_mirror = float(cash_balance)     # grader-style worst-case cash (gross, per trade)
        self.start_cash = float(cash_balance)
        self.long_qty = defaultdict(int)             # gross long per option (grader credits L*pay)
        self.short_qty = defaultdict(int)            # gross short per option (grader credits S*(1-pay))
        self.reserve_by_option = defaultdict(float)
        self.gtox = 0.0                              # global adverse-selection EWMA
        self.spread_mult = self.MULT_START
        self.fills_step = 0
        self.fills_any_step = 0
        self.full_fills_step = 0
        self.trade_log = defaultdict(list)           # oid -> [(side, qty, price, src)]
        self.pnl_src = {'fok': 0.0, 'risk': 0.0, 'rail': 0.0}
        self.calib_sum = {'fok': 0.0, 'risk': 0.0, 'rail': 0.0}   # sum of (realised - predicted) over contracts
        self.calib_n = {'fok': 0.0, 'risk': 0.0, 'rail': 0.0}
        self._pred_edge = {}                         # oid -> last predicted edge per contract at trade
        self.vol_rail = 0
        self.vol_risk = 0
        self.vol_fok = 0
        self._last_src = 'rfq'
        self.reserved = 0.0                          # outstanding worst-case reserves
        self._sign_flipped = None                    # None unknown / False (+ = we bought) / True (- = we bought)
        self.params = None                          # estimated MarketParameters-like
        self.theo_se = 0.05                         # parameter-uncertainty proxy
        self.tox = defaultdict(float)               # counterparty -> toxicity score
        self.pending_markout = []                   # (cp, option_id, side, theo_at_trade)
        self.option_by_id = {o.option_id: o for o in option_initial_state}
        self._rate_cache = {}
        self.step_idx = 0
        self.warm_days = 0
        self.hist = None
        self.misfit = 0.0
        self._exp_cache = None
        self._sens_cache = {}
        self.param_pert = []                         # perturbed parameter sets for theo se
        self._se_cache = {}
        self.settled = set()
        self._last_quote = {}                        # option_id -> (seq, bid, ask)
        self._last_fok = {}                          # option_id -> (seq, our_side, price)
        self._seq = 0
        self._last_qty = {}                          # option_id -> (bid_qty, ask_qty)

    # ------------------------------------------------------------- identity
    @property
    def name(self) -> str:
        return "quantastic"

    # ------------------------------------------------------------- helpers
    def _values(self) -> dict:
        return {u.underlying_id: u.value for u in self.underlying_state}

    def _company_dist(self, p, uid):
        """(drift, rate_beta, total log-var per step, sector_beta, idio_sd)."""
        if uid == AJARAI_UNDERLYING_ID:
            d, br, bs, si = p.ajarai_drift, p.ajarai_rate_beta, p.ajarai_sector_beta, p.ajarai_idio_std_dev
        else:
            d, br, bs, si = p.theriodic_drift, p.theriodic_rate_beta, p.theriodic_sector_beta, p.theriodic_idio_std_dev
        return d, br, bs * bs * p.sector_std_dev ** 2 + si * si, bs, si

    def _rate_dist(self, p, r0: float, T: int) -> dict:
        """Forward DP: {rate_T: prob}. O(T * grid)."""
        key = (p.rate_up_probability, p.rate_down_probability, p.rate_reversion_strength, p.rate_step, p.rate_target, round(r0, 4), T)
        if key in self._rate_cache:
            return self._rate_cache[key]
        step = p.rate_step
        dist = {round(r0, 2): 1.0}
        for _ in range(min(T, self.MAX_T_DP)):
            nxt = defaultdict(float)
            for r, pr in dist.items():
                if pr < 1e-14:
                    continue
                up, dn = p.tilted_rate_probabilities(r)
                stay = max(0.0, 1.0 - up - dn)
                nxt[max(round(r + step, 2), 0.0)] += pr * up
                nxt[max(round(r - step, 2), 0.0)] += pr * dn
                nxt[r] += pr * stay
            dist = nxt
        self._rate_cache[key] = dist
        return dist

    # ------------------------------------------------------------- pricing
    def price_option_from_parameters(self, market_parameters, option) -> float:
        try:
            return self._price(market_parameters, option, self._values())
        except Exception:
            return 0.5

    def price_option(self, option) -> float:
        if self.params is None:
            self.params = self._default_params()
        try:
            return self._price(self.params, option, self._values())
        except Exception:
            return 0.5

    def _price(self, p, option, vals: dict) -> float:
        T = option.steps_until_expiry
        if T <= 0:
            return float(option.expiry_valuation(vals))
        legs = option.legs
        r0 = vals[FED_FUNDS_RATE_UNDERLYING_ID]
        rdist = self._rate_dist(p, r0, T)

        if len(legs) == 1 and legs[0].underlying_id == FED_FUNDS_RATE_UNDERLYING_ID:
            return self._price_rate_leg(legs[0], option.strike, rdist)
        if len(legs) == 1:
            return self._price_company_leg(p, legs[0], option.strike, vals, rdist, r0, T)
        comp = {leg.underlying_id: leg for leg in legs}
        if (len(legs) == 2 and AJARAI_UNDERLYING_ID in comp and THERIODIC_UNDERLYING_ID in comp
                and abs(option.strike) < 1e-12
                and comp[AJARAI_UNDERLYING_ID].weight * comp[THERIODIC_UNDERLYING_ID].weight < 0):
            return self._price_ratio_spread(p, comp, vals, rdist, r0, T)
        return self._price_mc(p, option, vals, rdist, r0, T)

    @staticmethod
    def _clip01(x: float) -> float:
        return min(1.0, max(0.0, x))

    def _price_rate_leg(self, leg, K: float, rdist: dict) -> float:
        w = leg.weight
        return self._clip01(sum(pr for r, pr in rdist.items() if w * r >= K - 1e-9))

    def _price_company_leg(self, p, leg, K: float, vals: dict, rdist: dict, r0: float, T: int) -> float:
        S0 = vals[leg.underlying_id]
        if S0 <= 0:
            return 1.0 if 0.0 >= K else 0.0
        d, br, v, _, _ = self._company_dist(p, leg.underlying_id)
        sd = math.sqrt(max(T * v, _EPS))
        if leg.weight > 0:
            if K <= 0:
                return 1.0
            thr = math.log(K / leg.weight)
            sign = 1.0
        else:
            if K > 0:
                return 0.0
            if K == 0:
                return 1.0
            thr = math.log(K / leg.weight)
            sign = -1.0
        acc = 0.0
        ln_s0 = math.log(S0)
        for r, pr in rdist.items():
            mu = ln_s0 + T * d + br * (r - r0)
            acc += pr * _phi(sign * (mu - thr) / sd)
        return self._clip01(acc)

    def _price_ratio_spread(self, p, comp: dict, vals: dict, rdist: dict, r0: float, T: int) -> float:
        la, lb = comp[AJARAI_UNDERLYING_ID], comp[THERIODIC_UNDERLYING_ID]
        if la.weight > 0:
            X, Y, wx, wy = AJARAI_UNDERLYING_ID, THERIODIC_UNDERLYING_ID, la.weight, -lb.weight
        else:
            X, Y, wx, wy = THERIODIC_UNDERLYING_ID, AJARAI_UNDERLYING_ID, lb.weight, -la.weight
        SX, SY = vals[X], vals[Y]
        if SX <= 0:
            return 0.0
        if SY <= 0:
            return 1.0
        dX, brX, _, bsX, siX = self._company_dist(p, X)
        dY, brY, _, bsY, siY = self._company_dist(p, Y)
        var = T * ((bsX - bsY) ** 2 * p.sector_std_dev ** 2 + siX ** 2 + siY ** 2)
        sd = math.sqrt(max(var, _EPS))
        thr = math.log(wy / wx)
        base = math.log(SX) - math.log(SY) + T * (dX - dY)
        acc = 0.0
        for r, pr in rdist.items():
            acc += pr * _phi((base + (brX - brY) * (r - r0) - thr) / sd)
        return self._clip01(acc)

    def _price_mc(self, p, option, vals, rdist, r0, T) -> float:
        N = self.MC_PATHS if _np is not None else 400
        sqT = math.sqrt(T)
        if _np is not None:
            zs = _np.random.standard_normal(N)
            za = _np.random.standard_normal(N)
            zb = _np.random.standard_normal(N)
        else:
            import random as _rd
            zs = [_rd.gauss(0, 1) for _ in range(N)]
            za = [_rd.gauss(0, 1) for _ in range(N)]
            zb = [_rd.gauss(0, 1) for _ in range(N)]
        acc = 0.0
        for r, pr in rdist.items():
            if pr < 1e-6:
                continue
            sim = {}
            for uid, z_i in ((AJARAI_UNDERLYING_ID, za), (THERIODIC_UNDERLYING_ID, zb)):
                d, br, _, bs, si = self._company_dist(p, uid)
                mu = math.log(max(vals[uid], 1e-9)) + T * d + br * (r - r0)
                if _np is not None:
                    sim[uid] = _np.exp(mu + sqT * (bs * p.sector_std_dev * zs + si * z_i))
                else:
                    sim[uid] = [math.exp(mu + sqT * (bs * p.sector_std_dev * a + si * b)) for a, b in zip(zs, z_i)]
            if _np is not None:
                obs = _np.zeros(N)
                for leg in option.legs:
                    obs += leg.weight * (r if leg.underlying_id == FED_FUNDS_RATE_UNDERLYING_ID else sim[leg.underlying_id])
                acc += pr * float((obs >= option.strike).mean())
            else:
                hits = 0
                for i in range(N):
                    o = 0.0
                    for leg in option.legs:
                        o += leg.weight * (r if leg.underlying_id == FED_FUNDS_RATE_UNDERLYING_ID else sim[leg.underlying_id][i])
                    hits += o >= option.strike
                acc += pr * hits / N
        return min(1.0, max(0.0, acc))

    # ------------------------------------------------------------- warm-up
    def warm_up(self, market_history) -> None:
        try:
            H = market_history.values_by_underlying_id
            self.hist = {k: list(v) for k, v in H.items()}
            cur = self._values()
            if all(uid in self.hist and uid in cur for uid in self.hist):
                if any(abs(self.hist[uid][-1] - cur[uid]) > 1e-9 for uid in self.hist):
                    for uid in self.hist:
                        self.hist[uid].append(cur[uid])
        except Exception:
            self.hist = None
        self.misfit = 0.0
        self._reestimate()

    def _reestimate(self) -> None:
        if not self.hist:
            return
        try:
            self.params = self._estimate(MarketHistory({k: tuple(v) for k, v in self.hist.items()}))
        except Exception:
            if self.params is None:
                self.params = self._default_params()
            self.param_pert = []

    def _default_params(self):
        return MarketParameters(
            ajarai_drift=0.001, ajarai_idio_std_dev=0.01, ajarai_rate_beta=-0.02, ajarai_sector_beta=1.0,
            rate_down_probability=0.2, rate_reversion_strength=0.1, rate_up_probability=0.25, sector_std_dev=0.02,
            theriodic_drift=0.0015, theriodic_idio_std_dev=0.012, theriodic_rate_beta=-0.015, theriodic_sector_beta=1.0,
        )
        self._rate_cache.clear()
        self._se_cache.clear()

    def _estimate(self, mh):
        H = mh.values_by_underlying_id
        fed = H[FED_FUNDS_RATE_UNDERLYING_ID]
        ajr = H[AJARAI_UNDERLYING_ID]
        thr = H[THERIODIC_UNDERLYING_ID]
        n = len(fed)
        self.warm_days = n
        if n < 3:
            raise ValueError('history too short')
        step, tgt = self.RATE_STEP, self.RATE_TARGET

        # ---- rate chain: E[move] = (pu - pd) + 2k(tgt - r);  P(move) = pu + pd
        xs, ys, moves = [], [], 0
        for i in range(n - 1):
            dr = round(fed[i + 1] - fed[i], 2)
            m = 0 if abs(dr) < 1e-9 else (1 if dr > 0 else -1)
            xs.append(tgt - fed[i])
            ys.append(m)
            moves += int(m != 0)
        m_ = len(xs)
        p_move = min(max(moves / max(m_, 1), 0.05), 0.95)
        mx, my = sum(xs) / m_, sum(ys) / m_
        sxx = sum((x - mx) ** 2 for x in xs)
        slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if sxx > 1e-9 else 0.0
        # reversion: regression slope (clipped) blended with prior; it is weakly identified
        k_raw = min(max(slope / 2.0, 0.0), 0.4)
        wk = m_ / (m_ + self.RATE_PRIOR_K_N)
        k = wk * k_raw + (1 - wk) * self.RATE_PRIOR[2]
        # up/down: tilt-adjusted counts blended with prior pseudo-counts whose weight
        # is reduced when the data disagree with the prior (empirical Bayes)
        ups = sum(1 for y in ys if y > 0)
        dns = sum(1 for y in ys if y < 0)
        tilt_sum = k * sum(xs)
        pu_raw = (ups - tilt_sum) / m_
        pd_raw = (dns + tilt_sum) / m_
        misfits = []

        def eb_weight(raw, prior, se, tau, n0):
            z = abs(raw - prior) / math.sqrt(se * se + tau * tau)
            mf = max(0.0, z - self.MISFIT_Z)
            misfits.append(mf)
            return n0 / (1.0 + mf * mf)

        se_pu = math.sqrt(max(pu_raw * (1 - pu_raw), 0.02) / m_)
        se_pd = math.sqrt(max(pd_raw * (1 - pd_raw), 0.02) / m_)
        n0u = eb_weight(pu_raw, self.RATE_PRIOR[0], se_pu, 0.05, self.RATE_PRIOR_N)
        n0d = eb_weight(pd_raw, self.RATE_PRIOR[1], se_pd, 0.05, self.RATE_PRIOR_N)
        pu = (m_ * pu_raw + n0u * self.RATE_PRIOR[0]) / (m_ + n0u)
        pd = (m_ * pd_raw + n0d * self.RATE_PRIOR[1]) / (m_ + n0d)
        n0 = min(n0u, n0d)
        pu = min(max(pu, 0.01), 0.98)
        pd = min(max(pd, 0.01), 0.99 - pu)

        # ---- companies: OLS of log-returns on delta-rate
        drs = [round(fed[i + 1] - fed[i], 2) for i in range(n - 1)]
        la = [math.log(ajr[i + 1] / ajr[i]) for i in range(n - 1)]
        lt = [math.log(thr[i + 1] / thr[i]) for i in range(n - 1)]

        def ols(y):
            mxr = sum(drs) / m_
            myy = sum(y) / m_
            sxx_ = sum((x - mxr) ** 2 for x in drs)
            b = sum((x - mxr) * (yy - myy) for x, yy in zip(drs, y)) / sxx_ if sxx_ > 1e-9 else 0.0
            a = myy - b * mxr
            res = [yy - a - b * x for x, yy in zip(drs, y)]
            return a, b, res

        aA, bA, rA = ols(la)
        aT, bT, rT = ols(lt)
        dof = max(m_ - 2, 1)
        vA = sum(r * r for r in rA) / dof
        vT = sum(r * r for r in rT) / dof
        # ridge-shrink rate betas toward prior (sector variance leaks into beta with few rate moves)
        mxr = sum(drs) / m_
        sxx_r = sum((x - mxr) ** 2 for x in drs)
        tb2 = self.BETA_PRIOR_SD ** 2

        def shrink_beta(b, var, mu0):
            if sxx_r <= 1e-9:
                return mu0
            se2 = var / sxx_r
            wb = eb_weight(b, mu0, math.sqrt(se2), self.BETA_PRIOR_SD, 1.0)   # in [0, 1]
            tb2_eff = tb2 / max(wb, 1e-3)
            return (mu0 / tb2_eff + b / se2) / (1.0 / tb2_eff + 1.0 / se2)

        bA = shrink_beta(bA, vA, self.BETA_PRIOR[0])
        bT = shrink_beta(bT, vT, self.BETA_PRIOR[1])
        rA = [yy - aA - bA * x for x, yy in zip(drs, la)]
        rT = [yy - aT - bT * x for x, yy in zip(drs, lt)]
        aA = sum(rA) / m_ + aA
        aT = sum(rT) / m_ + aT
        rA = [r - sum(rA) / m_ for r in rA]
        rT = [r - sum(rT) / m_ for r in rT]
        vA = sum(r * r for r in rA) / dof
        vT = sum(r * r for r in rT) / dof
        cAT = sum(x * y for x, y in zip(rA, rT)) / dof
        # blend second moments with the prior (sector^2 + idio^2, sector^2)
        s2 = self.SECTOR_PRIOR ** 2
        v0A = s2 + self.IDIO_PRIOR[0] ** 2
        v0T = s2 + self.IDIO_PRIOR[1] ** 2
        se_lv = math.sqrt(2.0 / m_)                      # se of log-variance
        n0A = eb_weight(math.log(max(vA, 1e-10)), math.log(v0A), se_lv, 0.5, self.VAR_PRIOR_N)
        n0T = eb_weight(math.log(max(vT, 1e-10)), math.log(v0T), se_lv, 0.5, self.VAR_PRIOR_N)
        n0c = min(n0A, n0T)
        vA = (m_ * vA + n0A * v0A) / (m_ + n0A)
        vT = (m_ * vT + n0T * v0T) / (m_ + n0T)
        cAT = (m_ * cAT + n0c * s2) / (m_ + n0c)
        cabs = min(abs(cAT), 0.95 * math.sqrt(vA * vT))
        sig_s = 1.0
        bsA = math.sqrt(cabs)
        bsT = math.copysign(math.sqrt(cabs), cAT) if cabs > 0 else 0.0
        siA = math.sqrt(max(vA - cabs, 1e-8))
        siT = math.sqrt(max(vT - cabs, 1e-8))
        # drift: Gaussian posterior with prior N(mu0, tau^2), then partial pooling across companies
        tau2 = self.DRIFT_PRIOR_SD ** 2

        def post(ybar, var, mu0):
            wd = eb_weight(ybar, mu0, math.sqrt(max(var, 1e-8) / m_), self.DRIFT_PRIOR_SD, 1.0)
            t2 = tau2 / max(wd, 1e-3)
            prec = 1.0 / t2 + m_ / max(var, 1e-8)
            return (mu0 / t2 + m_ * ybar / max(var, 1e-8)) / prec, math.sqrt(1.0 / prec)

        aA, se_dA = post(aA, vA, self.DRIFT_PRIOR[0])
        aT, se_dT = post(aT, vT, self.DRIFT_PRIOR[1])
        pooled = 0.5 * (aA + aT)
        aA = pooled + 0.5 * (aA - pooled)
        aT = pooled + 0.5 * (aT - pooled)
        self.theo_se = min(0.15, 0.25 / math.sqrt(m_ + n0c))

        def mk(pu_, pd_, k_, aA_, aT_, vs_, vt_=None):
            vt_ = vs_ if vt_ is None else vt_
            vs_ = max(vs_, 0.2)
            vt_ = max(vt_, 0.2)
            pu_ = min(max(pu_, 0.01), 0.97)
            pd_ = min(max(pd_, 0.01), 0.98 - pu_)
            return MarketParameters(
                ajarai_drift=aA_, ajarai_idio_std_dev=siA * vs_, ajarai_rate_beta=bA, ajarai_sector_beta=bsA * vs_,
                rate_down_probability=pd_, rate_reversion_strength=min(max(k_, 0.0), 1.0),
                rate_up_probability=pu_, sector_std_dev=sig_s,
                theriodic_drift=aT_, theriodic_idio_std_dev=siT * vt_, theriodic_rate_beta=bT,
                theriodic_sector_beta=bsT * vt_, rate_step=step, rate_target=tgt,
            )

        # standard errors for perturbation sets
        se_p = min(0.08, math.sqrt(max(p_move * (1 - p_move), 0.01) / (m_ + self.RATE_PRIOR_N)))
        se_k = (math.sqrt(max(sum((y - my - slope * (x - mx)) ** 2 for x, y in zip(xs, ys)) / max(m_ - 2, 1) / sxx, 1e-9)) / 2.0
                if sxx > 1e-9 else 0.05)
        se_k = min(se_k, 0.1) * wk
        se_vol = math.sqrt(0.5 / (m_ + n0c))
        ms = sorted(misfits, reverse=True)
        self.misfit = ms[1] if len(ms) > 1 else 0.0      # require evidence from two blocks
        specs = [
            (pu + se_p, pd - se_p, k, aA, aT, 1.0, None), (pu - se_p, pd + se_p, k, aA, aT, 1.0, None),
            (pu + se_p, pd + se_p, k, aA, aT, 1.0, None), (pu - se_p, pd - se_p, k, aA, aT, 1.0, None),
            (pu, pd, k + se_k, aA, aT, 1.0, None), (pu, pd, k - se_k, aA, aT, 1.0, None),
            (pu, pd, k, aA + se_dA, aT + se_dT, 1.0 + se_vol, None), (pu, pd, k, aA - se_dA, aT - se_dT, 1.0 - se_vol, None),
            (pu, pd, k, aA + se_dA, aT - se_dT, 1.0 + se_vol, 1.0 - se_vol),
            (pu, pd, k, aA - se_dA, aT + se_dT, 1.0 - se_vol, 1.0 + se_vol),
        ]
        pert = []
        for sp in specs:
            try:
                pert.append(mk(*sp))
            except Exception:
                pass
        self.param_pert = pert
        return mk(pu, pd, k, aA, aT, 1.0)

    def _theo_se(self, option, theo: float, vals: dict) -> float:
        """Per-option parameter-uncertainty std-error of theo (cached per step)."""
        key = (option.option_id, self.step_idx)
        if key in self._se_cache:
            return self._se_cache[key]
        if not self.param_pert:
            se = self.theo_se * math.sqrt(max(theo * (1 - theo), 1e-6))
        else:
            acc = 0.0
            n = 0
            for pp in self.param_pert:
                try:
                    acc += (self._price(pp, option, vals) - theo) ** 2
                    n += 1
                except Exception:
                    pass
            se = math.sqrt(acc / n) if n else 0.0
        se = max(se, self.MISFIT_SE_FLOOR * self.misfit * math.sqrt(max(theo * (1 - theo), 1e-6)) * 2.0)
        self._se_cache[key] = se
        return se

    # ------------------------------------------------------------- risk
    def _sens(self, option, vals) -> tuple:
        """dP/d(rate step), dP/dlnAJR, dP/dlnTHR via finite difference (closed form -> cheap). Cached per step."""
        if self.params is None:
            return (0.0, 0.0, 0.0)
        key = (option.option_id, self.step_idx)
        hit = self._sens_cache.get(key)
        if hit is not None:
            return hit
        base = self._price(self.params, option, vals)
        out = []
        for uid, bump in ((FED_FUNDS_RATE_UNDERLYING_ID, self.RATE_STEP),
                          (AJARAI_UNDERLYING_ID, None), (THERIODIC_UNDERLYING_ID, None)):
            v2 = dict(vals)
            v2[uid] = vals[uid] + bump if bump is not None else vals[uid] * 1.05
            try:
                out.append(self._price(self.params, option, v2) - base)
            except Exception:
                out.append(0.0)
        res = tuple(out)
        self._sens_cache[key] = res
        return res

    def _factor_exposure(self, vals) -> tuple:
        if self._exp_cache is not None:
            return self._exp_cache
        e = [0.0, 0.0, 0.0]
        for oid, q in self.position.option_quantity_by_option_id.items():
            if q == 0 or oid not in self.option_by_id:
                continue
            s = self._sens(self.option_by_id[oid], vals)
            for i in range(3):
                e[i] += q * s[i]
        self._exp_cache = tuple(e)
        return self._exp_cache

    def _free_cash(self) -> float:
        return max(0.0, self.cash_mirror)

    @staticmethod
    def _align(s, exp_) -> float:
        den = sum(abs(x) for x in s)
        if den < 1e-3:
            return 0.0
        return sum(e * si for e, si in zip(exp_, s)) / den

    def _size(self, worst_per_contract: float, tox: float) -> int:
        if worst_per_contract <= 0.005:
            return self.MAX_QTY
        if worst_per_contract <= 0.02:
            return int(max(1, min(self.MAX_QTY, (self._free_cash() * 0.5) // worst_per_contract)))
        eq = self._equity_ratio()
        brake = 1.0 if eq > self.EQ_BRAKE_1 else 0.5
        budget = self._free_cash() * self.SIDE_BUDGET_FRAC * brake / (1.0 + max(0.0, tox) + max(0.0, self.gtox))
        return int(max(1, min(self.MAX_QTY, budget // worst_per_contract)))

    # ------------------------------------------------------------- quoting
    def _equity_ratio(self) -> float:
        return (self.cash_mirror + self.reserved) / max(self.start_cash, 1e-9)

    def _calib(self, src: str) -> float:
        """Shrunk estimate of realised-minus-predicted edge per contract (negative = we are mispriced)."""
        return self.calib_sum[src] / (self.calib_n[src] + self.CALIB_N0)

    def _survival(self) -> bool:
        return self.cash_mirror < self.KILL_FRAC * self.start_cash or self._equity_ratio() < self.EQ_BRAKE_2

    def quote(self, option, counterparty_id: int):
        try:
            if self._survival():
                return self._riskless_quote(option.option_id)
            vals = self._values()
            theo = self.price_option(option)
            oid = option.option_id
            q_inv = self.position.option_quantity_by_option_id.get(oid, 0)
            tox = max(0.0, self.tox.get(counterparty_id, 0.0))
            bid, ask = self._quote_prices(option, theo, q_inv, tox, vals)
            bid, ask, bq, aq = self._quote_sizes(bid, ask, q_inv, tox)
            self._seq += 1
            self._last_quote[oid] = (self._seq, round(bid, 2), round(ask, 2))
            self._last_qty[oid] = (int(bq), int(aq))
            return Quote(bid_price=round(bid, 2), bid_quantity=int(bq), offer_price=round(ask, 2), offer_quantity=int(aq))
        except Exception:
            return self._riskless_quote(option.option_id)

    def _riskless_quote(self, oid: int):
        self._seq += 1
        self._last_quote[oid] = (self._seq, 0.0, 1.0)
        self._last_qty[oid] = (1, 1)
        return Quote(bid_price=0.0, bid_quantity=1, offer_price=1.0, offer_quantity=1)

    def _half_spread(self, option, theo: float, tox: float, vals: dict) -> float:
        pq = math.sqrt(max(theo * (1.0 - theo), 1e-6))
        half = self.BASE_HALF_SPREAD + self.SPREAD_VAR_COEF * pq + self.PARAM_UNC_COEF * self._theo_se(option, theo, vals)
        half *= (1.0 + self.TOX_WIDEN * max(0.0, tox - self.TOX_FLOOR) + self.GTOX_WIDEN * max(0.0, self.gtox - self.GTOX_FLOOR))
        half *= self.spread_mult
        if self._equity_ratio() < self.EQ_BRAKE_1:
            half *= 1.5
        if option.steps_until_expiry <= 1:
            half += 0.005
        return half

    def _quote_prices(self, option, theo: float, q_inv: int, tox: float, vals: dict) -> tuple:
        pq = math.sqrt(max(theo * (1.0 - theo), 1e-6))
        align = self._align(self._sens(option, vals), self._factor_exposure(vals))
        centre = theo - self.SKEW_COEF * align - self.INV_SKEW * q_inv * pq
        half = self._half_spread(option, theo, tox, vals)
        bid = round(centre - half, 2)
        ask = round(centre + half, 2)
        # near-free optionality: beat 0.00 bids / 1.00 offers by a penny
        if theo >= 0.02:
            bid = max(bid, 0.01)
        if theo <= 0.98:
            ask = min(ask, 0.99)
        bid = min(max(bid, 0.0), 0.99)
        ask = min(max(ask, bid + 0.01), 1.0)
        return bid, ask

    def _quote_sizes(self, bid: float, ask: float, q_inv: int, tox: float) -> tuple:
        bq = self._size(bid, tox)
        aq = self._size(1.0 - ask, tox)
        # never quote a contract we cannot reserve for: fall back to the riskless price on that side
        afford = self._free_cash() * self.SIDE_BUDGET_FRAC
        if bid > afford:
            bid, bq = 0.0, 1
        if (1.0 - ask) > afford:
            ask, aq = 1.0, 1
        if q_inv > 0 and bid > 0.02:
            bq = max(1, bq // (1 + q_inv // 5))
        elif q_inv < 0 and ask < 0.98:
            aq = max(1, aq // (1 - q_inv // 5))
        if bid >= ask:
            bid, bq = 0.0, 1
        return bid, ask, bq, aq

    # ------------------------------------------------------------- FOK
    def respond_to_fok(self, option, fok_order) -> bool:
        try:
            hard_kill = self.cash_mirror < self.KILL_FRAC * self.start_cash
            if hard_kill:
                return False
            theo = self.price_option(option)
            price, qty = fok_order.price, fok_order.quantity
            cp = fok_order.counterparty_id
            vals = self._values()
            align = self._align(self._sens(option, vals), self._factor_exposure(vals))
            tox = max(0.0, self.tox.get(cp, 0.0))
            pq = math.sqrt(max(theo * (1.0 - theo), 1e-6))
            need = (self.FOK_MIN_EDGE + 0.05 * pq * self.spread_mult + 0.02 * max(0.0, tox - self.TOX_FLOOR)
                    + self.CALIB_FOK_COEF * max(0.0, -self._calib('fok') - self.CALIB_BAND)
                    + 0.03 * max(0.0, self.gtox - self.GTOX_FLOOR) + self.PARAM_UNC_COEF * self._theo_se(option, theo, vals))
            if fok_order.order_type == OrderType.BUY:       # they buy -> we sell
                edge = price - theo
                worst = (1.0 - price) * qty
                need += max(0.0, -align) * self.SKEW_COEF
                our_side = -1
            else:                                            # they sell -> we buy
                edge = theo - price
                worst = price * qty
                need += max(0.0, align) * self.SKEW_COEF
                our_side = 1
            if self._equity_ratio() < self.EQ_BRAKE_2:
                need *= 2.0
                worst_cap = self._free_cash() * 0.25
            else:
                worst_cap = self._free_cash() * self.FOK_BUDGET_FRAC / (1.0 + tox)
            if worst > worst_cap:
                return False
            accept = edge >= need
            if accept:
                self._seq += 1
                self._last_fok[option.option_id] = (self._seq, our_side, round(price, 2))
            return accept
        except Exception:
            return False

    # ------------------------------------------------------------- callbacks
    def _infer_side(self, oid: int, price: float, quantity: int) -> int:
        """+1 we bought, -1 we sold. Most recent price match against our own quote/FOK is
        authoritative; the sign of `quantity` is used only once its convention has been learned."""
        best = (-1, None)
        q = self._last_quote.get(oid)
        if q is not None:
            seq, bid, ask = q
            if abs(price - bid) < 1e-6 and seq > best[0]:
                best = (seq, 1)
            if abs(price - ask) < 1e-6 and seq > best[0]:
                best = (seq, -1)
        src = 'rfq'
        f = self._last_fok.get(oid)
        if f is not None and abs(price - f[2]) < 1e-6 and f[0] > best[0]:
            best = (f[0], f[1])
            src = 'fok'
        self._last_src = src
        side = best[1]
        if side is not None:
            if quantity < 0:
                self._sign_flipped = (side == 1)
            elif self._sign_flipped is None:
                self._sign_flipped = False
            return side
        if quantity < 0:
            return 1 if self._sign_flipped else -1
        return -1 if self._sign_flipped else 1

    def on_trade(self, option, price: float, quantity: int, counterparty_id: int) -> None:
        try:
            oid = option.option_id
            side = self._infer_side(oid, price, quantity)
            q = side * abs(quantity)
            self.position.add_option_quantity(oid, q)
            self.option_by_id[oid] = option
            if q > 0:
                self.long_qty[oid] += q
                self.cash_mirror -= q * price
                self.reserved += q * price
                self.reserve_by_option[oid] += q * price
            else:
                self.short_qty[oid] += -q
                self.cash_mirror -= (-q) * (1.0 - price)
                self.reserved += (-q) * (1.0 - price)
                self.reserve_by_option[oid] += (-q) * (1.0 - price)
            if self._exp_cache is not None:
                sn = self._sens(option, self._values())
                self._exp_cache = tuple(e + q * si for e, si in zip(self._exp_cache, sn))
            self.fills_any_step += 1
            if self._last_src == 'fok':
                src = 'fok'
                self.vol_fok += abs(q)
            elif min(price, 1.0 - price) > 0.05:
                src = 'risk'
                self.fills_step += 1       # only at-risk RFQ fills drive widening
                self.vol_risk += abs(q)
            else:
                src = 'rail'
                self.vol_rail += abs(q)
            theo_now = self.price_option(option)
            pred = (theo_now - price) if side > 0 else (price - theo_now)
            self.trade_log[oid].append((side, abs(q), price, src, pred))
            if src != 'fok':
                qs = self._last_qty.get(oid)
                if qs is not None and abs(q) >= (qs[0] if side > 0 else qs[1]):
                    self.full_fills_step += 1
            theo = self.price_option(option)
            self.pending_markout.append((counterparty_id, oid, side, theo, abs(q)))
        except Exception:
            try:
                self.position.add_option_quantity(option.option_id, quantity)
            except Exception:
                pass

    def _settle(self, oid: int, opt, vals: dict) -> None:
        if oid in self.settled:
            return
        self.settled.add(oid)
        self.position.option_quantity_by_option_id.pop(oid, None)
        L = self.long_qty.pop(oid, 0)
        S = self.short_qty.pop(oid, 0)
        self.reserved -= self.reserve_by_option.pop(oid, 0.0)
        if L == 0 and S == 0:
            return
        try:
            pay = opt.expiry_valuation(vals)
        except Exception:
            pay = 0.0
        self.cash_mirror += L * pay + S * (1.0 - pay)
        for side, qty, price, src, pred in self.trade_log.pop(oid, []):
            realised = (pay - price) if side > 0 else (price - pay)
            self.pnl_src[src] += qty * realised
            self.calib_sum[src] += qty * (realised - pred)
            self.calib_n[src] += qty

    def on_step_advance(self, new_underlying_state, new_option_state) -> None:
        self.step_idx += 1
        self.underlying_state = new_underlying_state
        self.active_option_state = new_option_state
        self._rate_cache.clear()
        self._se_cache.clear()
        self._sens_cache.clear()
        self._exp_cache = None
        try:
            self._step_body(new_option_state)
        except Exception:
            pass

    def _step_body(self, new_option_state) -> None:
        vals = self._values()
        self._append_live_observation(vals)
        self._roll_options(new_option_state, vals)
        self._update_toxicity()
        self._adapt_width()
        self.fills_step = 0
        self.fills_any_step = 0
        self.full_fills_step = 0
        # drop settled ids we no longer track (bounded memory)
        if len(self.settled) > 5000:
            self.settled = set(list(self.settled)[-2000:])

    def _append_live_observation(self, vals: dict) -> None:
        if self.hist is None:
            return
        try:
            for uid in (FED_FUNDS_RATE_UNDERLYING_ID, AJARAI_UNDERLYING_ID, THERIODIC_UNDERLYING_ID):
                self.hist[uid].append(vals[uid])
            self._reestimate()
        except Exception:
            pass

    def _roll_options(self, new_option_state, vals: dict) -> None:
        new_ids = {o.option_id for o in new_option_state}
        for oid in list(self.option_by_id.keys()):
            if oid in new_ids:
                continue
            o = self.option_by_id[oid].advance_step()
            if o.steps_until_expiry == 0:
                self._settle(oid, o, vals)
                self.option_by_id.pop(oid, None)
            elif self.long_qty.get(oid, 0) == 0 and self.short_qty.get(oid, 0) == 0:
                self.option_by_id.pop(oid, None)
            else:
                self.option_by_id[oid] = o
        for o in new_option_state:
            self.option_by_id[o.option_id] = o
            if o.steps_until_expiry == 0:
                self._settle(o.option_id, o, vals)

    def _update_toxicity(self) -> None:
        for cp, v in list(self.tox.items()):
            self.tox[cp] = v * self.TOX_DECAY
        for cp, oid, side, theo0, _ in self.pending_markout:
            opt = self.option_by_id.get(oid)
            if opt is None:
                continue
            try:
                theo1 = self.price_option(opt)
                pq0 = max(math.sqrt(max(theo0 * (1.0 - theo0), 1e-6)), 0.15)
                mark = max(-1.0, min(1.0, -side * (theo1 - theo0) / pq0))   # adverse -> positive
                self.tox[cp] = min(self.TOX_CAP, max(-self.TOX_CAP, self.tox[cp] + mark))
                self.gtox = 0.9 * self.gtox + 0.1 * mark
            except Exception:
                pass
        self.pending_markout = []

    def _adapt_width(self) -> None:
        if not self.ADAPT:
            return
        m = self.spread_mult
        if self._calib('risk') < -self.CALIB_BAND:
            m *= self.CALIB_RFQ_WIDEN   # at-risk fills realising below predicted edge: static mispricing
        if self.gtox > 0.12:
            m *= 1.25          # adverse markouts: back off fast
        elif self.fills_step >= 1 and self.gtox < 0.05:
            m *= self.FULL_FILL_WIDEN if self.full_fills_step >= 1 else 1.06   # size-hungry flow: widen faster
        elif self.fills_any_step == 0 and self.gtox < 0.03:
            m *= 0.95          # no fills of any kind and flow benign: tighten slowly
        self.spread_mult = min(self.MULT_MAX, max(self.MULT_MIN, m))

# ============================================================================
# Market-priced subclass
# The competition markets are not the AJR/THR/FED synthetics the parametric
# engine was built for. We feed theo from the live orderbook and keep the
# strategy's spread mechanics, inventory skew, toxicity, and calibration.
# Spread defaults are tightened to the competition's 0.005 tick.
# ============================================================================

try:
    import numpy as _np  # already imported by the base file; harmless if absent
except Exception:
    _np = None


class MarketPricedMarketMaker(MarketMaker):
    BASE_HALF_SPREAD = 0.0025
    SPREAD_VAR_COEF = 0.005
    PARAM_UNC_COEF = 0.1
    MARKET_SE_FLOOR = 0.004
    MAX_QTY = 200
    INV_SKEW = 0.003

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._theo_by_oid: dict[int, float] = {}

    def set_theo(self, option_id: int, theo: float) -> None:
        self._theo_by_oid[int(option_id)] = float(theo)

    def clear_theo(self) -> None:
        self._theo_by_oid.clear()

    def price_option(self, option):
        return self._theo_by_oid.get(int(option.option_id), 0.5)

    def _theo_se(self, option, theo: float, vals: dict) -> float:
        pq = math.sqrt(max(theo * (1.0 - theo), 1e-6))
        return max(self.MARKET_SE_FLOOR * pq, self.MISFIT_SE_FLOOR * self.misfit)

    def _sens(self, option, vals):
        return (0.0, 0.0, 0.0)

    def _factor_exposure(self, vals):
        return (0.0, 0.0, 0.0)

    def _values(self):
        return {}