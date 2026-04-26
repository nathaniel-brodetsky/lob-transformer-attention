import math
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Union


class LOBSnapshot:
    BID_PRICE = "bid_price"
    BID_SIZE = "bid_size"
    ASK_PRICE = "ask_price"
    ASK_SIZE = "ask_size"
    TIMESTAMP = "timestamp"
    REGIME_LABEL = "regime"


class RegimeDynamics:
    PARAMS: Dict[int, Dict[str, float]] = {
        0: {"spread_mean": 0.01, "spread_std": 0.002, "depth_skew": 1.0, "vol": 0.0005},
        1: {"spread_mean": 0.04, "spread_std": 0.012, "depth_skew": 0.6, "vol": 0.002},
        2: {"spread_mean": 0.08, "spread_std": 0.025, "depth_skew": 0.3, "vol": 0.005},
        3: {"spread_mean": 0.15, "spread_std": 0.05, "depth_skew": 0.15, "vol": 0.012},
    }


class LOBSynthesizer:

    def __init__(
            self,
            num_assets: int = 1,
            lob_depth: int = 10,
            mid_price_init: float = 100.0,
            tick_size: float = 0.01,
            seed: Optional[int] = 42,
    ) -> None:
        self.num_assets = num_assets
        self.lob_depth = lob_depth
        self.mid_price_init = mid_price_init
        self.tick_size = tick_size
        self.rng = np.random.default_rng(seed)

    def _build_regime_sequence(self, num_steps: int) -> List[int]:
        sequence: List[int] = []
        t = 0
        current_regime = 0

        transition_matrix = np.array([
            [0.97, 0.02, 0.007, 0.003],
            [0.05, 0.90, 0.04, 0.01],
            [0.02, 0.06, 0.88, 0.04],
            [0.01, 0.04, 0.05, 0.90],
        ])

        while t < num_steps:
            sequence.append(current_regime)
            probs = transition_matrix[current_regime]
            current_regime = int(self.rng.choice(4, p=probs))
            t += 1

        return sequence

    def _generate_mid_price_path(
            self, num_steps: int, regime_sequence: List[int], dt: float = 1.0
    ) -> np.ndarray:
        prices = np.zeros(num_steps)
        prices[0] = self.mid_price_init

        for t in range(1, num_steps):
            regime = regime_sequence[t]
            params = RegimeDynamics.PARAMS[regime]
            vol = params["vol"]
            shock = vol * math.sqrt(dt) * self.rng.standard_normal()
            prices[t] = prices[t - 1] * math.exp(shock)

        return prices

    def _generate_lob_snapshot(
            self, mid_price: float, regime: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        params = RegimeDynamics.PARAMS[regime]

        spread = max(
            self.tick_size,
            abs(self.rng.normal(params["spread_mean"], params["spread_std"])),
        )
        half_spread = spread / 2.0
        best_bid = mid_price - half_spread
        best_ask = mid_price + half_spread

        bid_prices = np.array([best_bid - i * self.tick_size for i in range(self.lob_depth)])
        ask_prices = np.array([best_ask + i * self.tick_size for i in range(self.lob_depth)])

        depth_skew = params["depth_skew"]
        base_size = self.rng.exponential(100.0 * depth_skew)

        bid_sizes = np.array([
            max(1.0, base_size * self.rng.exponential(1.0) * math.exp(-i * 0.15))
            for i in range(self.lob_depth)
        ])
        ask_sizes = np.array([
            max(1.0, base_size * self.rng.exponential(1.0) * math.exp(-i * 0.15))
            for i in range(self.lob_depth)
        ])

        if self.rng.random() < 0.05 * (regime + 1):
            level = self.rng.integers(0, self.lob_depth)
            bid_sizes[level] *= self.rng.uniform(5.0, 20.0)

        return bid_prices, bid_sizes, ask_prices, ask_sizes

    def synthesize(self, num_steps: int = 10000, dt: float = 1.0) -> pd.DataFrame:
        regime_sequence = self._build_regime_sequence(num_steps)
        mid_prices = self._generate_mid_price_path(num_steps, regime_sequence, dt)
        timestamps = np.arange(num_steps, dtype=np.float64) * dt

        records = []
        for t in range(num_steps):
            bp, bs, ap, as_ = self._generate_lob_snapshot(mid_prices[t], regime_sequence[t])
            row: Dict[str, Union[float, int]] = {LOBSnapshot.TIMESTAMP: timestamps[t]}

            for i in range(self.lob_depth):
                row[f"bid_price_{i}"] = bp[i]
                row[f"bid_size_{i}"] = bs[i]
                row[f"ask_price_{i}"] = ap[i]
                row[f"ask_size_{i}"] = as_[i]

            row[LOBSnapshot.REGIME_LABEL] = regime_sequence[t]
            records.append(row)

        return pd.DataFrame(records)
