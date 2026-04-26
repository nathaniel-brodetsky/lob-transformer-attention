import math
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Union
import torch
from torch.utils.data import Dataset, DataLoader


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


class LOBFeatureEngineer:

    def __init__(self, lob_depth: int = 10) -> None:
        self.lob_depth = lob_depth

    def compute_mid_price(self, df: pd.DataFrame) -> pd.Series:
        return (df["bid_price_0"] + df["ask_price_0"]) / 2.0

    def compute_spread(self, df: pd.DataFrame) -> pd.Series:
        return df["ask_price_0"] - df["bid_price_0"]

    def compute_order_imbalance(self, df: pd.DataFrame, depth: int = 5) -> pd.Series:
        bid_vol = sum(df[f"bid_size_{i}"] for i in range(depth))
        ask_vol = sum(df[f"ask_size_{i}"] for i in range(depth))
        total = bid_vol + ask_vol + 1e-9
        return (bid_vol - ask_vol) / total

    def extract_feature_matrix(self, df: pd.DataFrame) -> np.ndarray:
        T = len(df)
        features = np.zeros((T, self.lob_depth, 4), dtype=np.float32)

        for i in range(self.lob_depth):
            features[:, i, 0] = df[f"bid_price_{i}"].values
            features[:, i, 1] = df[f"bid_size_{i}"].values
            features[:, i, 2] = df[f"ask_price_{i}"].values
            features[:, i, 3] = df[f"ask_size_{i}"].values

        ref_price = features[:, 0, 0:1].copy()

        features[:, :, 0] = ((features[:, :, 0] - ref_price) / (ref_price + 1e-9)) * 10000.0
        features[:, :, 2] = ((features[:, :, 2] - ref_price) / (ref_price + 1e-9)) * 10000.0

        for j in [1, 3]:
            col_max = features[:, :, j].max(axis=1, keepdims=True) + 1e-9
            features[:, :, j] = features[:, :, j] / col_max

        return features


class LOBSequenceDataset(Dataset):

    def __init__(
            self,
            df: pd.DataFrame,
            seq_len: int = 64,
            lob_depth: int = 10,
            stride: int = 1,
    ) -> None:
        self.seq_len = seq_len
        self.lob_depth = lob_depth
        self.stride = stride

        engineer = LOBFeatureEngineer(lob_depth)
        self.features = engineer.extract_feature_matrix(df)
        self.timestamps = df[LOBSnapshot.TIMESTAMP].values.astype(np.float32)
        self.labels = df[LOBSnapshot.REGIME_LABEL].values.astype(np.int64)

        self.indices = list(range(0, len(df) - seq_len, stride))

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        start = self.indices[idx]
        end = start + self.seq_len

        lob_seq = self.features[start:end]
        ts_seq = self.timestamps[start:end]
        label = int(self.labels[end - 1])

        ts_norm = (ts_seq - ts_seq[0]) / (ts_seq[-1] - ts_seq[0] + 1e-9)

        return {
            "lob": torch.from_numpy(lob_seq).float(),
            "timestamps": torch.from_numpy(ts_norm).float(),
            "label": torch.tensor(label, dtype=torch.long),
        }


class LOBDataModule:

    def __init__(
            self,
            num_steps: int = 20000,
            seq_len: int = 64,
            lob_depth: int = 10,
            batch_size: int = 32,
            train_split: float = 0.7,
            val_split: float = 0.15,
            seed: int = 42,
            num_workers: int = 0,
    ) -> None:
        self.num_steps = num_steps
        self.seq_len = seq_len
        self.lob_depth = lob_depth
        self.batch_size = batch_size
        self.train_split = train_split
        self.val_split = val_split
        self.seed = seed
        self.num_workers = num_workers

        synthesizer = LOBSynthesizer(lob_depth=lob_depth, seed=seed)
        self.df = synthesizer.synthesize(num_steps=num_steps)

    def _split_df(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        n = len(self.df)
        train_end = int(n * self.train_split)
        val_end = int(n * (self.train_split + self.val_split))

        return (
            self.df.iloc[:train_end].reset_index(drop=True),
            self.df.iloc[train_end:val_end].reset_index(drop=True),
            self.df.iloc[val_end:].reset_index(drop=True),
        )

    def get_loaders(self) -> Tuple[DataLoader, DataLoader, DataLoader]:
        train_df, val_df, test_df = self._split_df()

        train_ds = LOBSequenceDataset(train_df, self.seq_len, self.lob_depth, stride=1)
        val_ds = LOBSequenceDataset(val_df, self.seq_len, self.lob_depth, stride=self.seq_len)
        test_ds = LOBSequenceDataset(test_df, self.seq_len, self.lob_depth, stride=self.seq_len)

        train_loader = DataLoader(
            train_ds, batch_size=self.batch_size, shuffle=True,
            num_workers=self.num_workers, pin_memory=True, drop_last=True,
        )
        val_loader = DataLoader(
            val_ds, batch_size=self.batch_size, shuffle=False,
            num_workers=self.num_workers, pin_memory=True,
        )
        test_loader = DataLoader(
            test_ds, batch_size=self.batch_size, shuffle=False,
            num_workers=self.num_workers, pin_memory=True,
        )

        return train_loader, val_loader, test_loader

    def get_dummy_batch(self, batch_size: int = 4) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ds = LOBSequenceDataset(
            self.df.iloc[: self.seq_len * batch_size + self.seq_len].reset_index(drop=True),
            self.seq_len,
            self.lob_depth,
            stride=self.seq_len,
        )
        samples = [ds[i] for i in range(min(batch_size, len(ds)))]
        lob = torch.stack([s["lob"] for s in samples])
        ts = torch.stack([s["timestamps"] for s in samples])
        labels = torch.stack([s["label"] for s in samples])
        return lob, ts, labels
