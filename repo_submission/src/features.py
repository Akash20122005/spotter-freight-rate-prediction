from __future__ import annotations

import numpy as np
import pandas as pd


def haversine_miles(lat1, lon1, lat2, lon2):
    """Compute great-circle distance in miles between coordinate pairs."""
    r_miles = 3958.8
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0) ** 2
    return 2.0 * r_miles * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


class FreightFeaturePipeline:
    """Leak-free data cleaning and feature engineering pipeline for freight load pricing."""

    def __init__(self, neg_weight_mode: str = "abs"):
        self.neg_weight_mode = neg_weight_mode
        self.city_coords: dict[str, tuple[float, float]] = {}
        self.daily_market: dict[str, float] = {}
        self.daily_quote: dict[str, float] = {}
        self.daily_equip_quote: dict[tuple[str, str], float] = {}
        self.equip_med_rpm: dict[str, float] = {}
        self.global_market_med: float = 1.0
        self.global_quote_med: float = 2.0

    def fit(self, train_df: pd.DataFrame, feature_ref_df: pd.DataFrame | None = None) -> "FreightFeaturePipeline":
        """Fit geographic lookups, unsupervised daily market medians, and training-only equipment RPM."""
        dfs = [train_df] if feature_ref_df is None else [train_df, feature_ref_df]

        # 1. Unified city -> (lat, lon) lookup (purely spatial metadata, zero target leakage)
        for df in dfs:
            for city, lat, lon in zip(df["pickup"], df["pickup_lat"], df["pickup_lon"]):
                if pd.notna(city) and pd.notna(lat) and pd.notna(lon):
                    self.city_coords[city] = (float(lat), float(lon))
            for city, lat, lon in zip(df["delivery"], df["delivery_lat"], df["delivery_lon"]):
                if pd.notna(city) and pd.notna(lat) and pd.notna(lon):
                    self.city_coords[city] = (float(lat), float(lon))

        # 2. Unsupervised daily market_index and quote_signal medians for missing-value imputation
        combined = pd.concat(dfs, ignore_index=True)
        self.daily_market = combined.groupby("date")["market_index"].median().to_dict()
        self.daily_quote = combined.groupby("date")["quote_signal"].median().to_dict()
        self.daily_equip_quote = combined.groupby(["date", "equipment"])["quote_signal"].median().to_dict()
        self.global_market_med = float(combined["market_index"].median())
        self.global_quote_med = float(combined["quote_signal"].median())

        # 3. Target-derived equipment median RPM computed strictly on labeled train_df
        train_rpm = train_df["posted_rate"] / np.maximum(train_df["distance"], 1.0)
        self.equip_med_rpm = train_rpm.groupby(train_df["equipment"]).median().to_dict()
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        X = df.copy()

        # A. Populate missing coordinates (e.g., for fixed December lane chart inputs)
        if "pickup_lat" not in X.columns:
            X["pickup_lat"] = X["pickup"].map(lambda c: self.city_coords.get(c, (np.nan, np.nan))[0])
            X["pickup_lon"] = X["pickup"].map(lambda c: self.city_coords.get(c, (np.nan, np.nan))[1])
        if "delivery_lat" not in X.columns:
            X["delivery_lat"] = X["delivery"].map(lambda c: self.city_coords.get(c, (np.nan, np.nan))[0])
            X["delivery_lon"] = X["delivery"].map(lambda c: self.city_coords.get(c, (np.nan, np.nan))[1])

        # B. Clean corrupted negative weights & preserve missingness flags
        X["weight_was_negative"] = (X["weight"] < 0).astype(int)
        X["weight_was_missing"] = X["weight"].isna().astype(int)
        if self.neg_weight_mode == "abs":
            X["weight_clean"] = X["weight"].abs()
        else:
            X["weight_clean"] = X["weight"].where(X["weight"] > 0, np.nan)

        # C. Impute missing market_index & quote_signal via daily medians
        if "market_index" not in X.columns:
            X["market_index"] = np.nan
        X["market_index_missing"] = X["market_index"].isna().astype(int)
        X["market_index"] = X["market_index"].fillna(X["date"].map(self.daily_market)).fillna(self.global_market_med)

        if "quote_signal" not in X.columns:
            X["quote_signal"] = np.nan
        equip_date_qs = [
            self.daily_equip_quote.get((d, e), self.daily_quote.get(d, self.global_quote_med))
            for d, e in zip(X["date"], X["equipment"])
        ]
        X["quote_signal"] = X["quote_signal"].fillna(pd.Series(equip_date_qs, index=X.index))

        # D. Temporal & cyclical seasonality features
        dt = pd.to_datetime(X["date"])
        X["dayofweek"] = dt.dt.dayofweek
        X["is_weekend"] = (X["dayofweek"] >= 5).astype(int)
        X["day"] = dt.dt.day
        X["month"] = dt.dt.month
        X["dayofyear"] = dt.dt.dayofyear
        X["weekofyear"] = dt.dt.isocalendar().week.astype(int)
        X["is_month_end"] = dt.dt.is_month_end.astype(int)
        X["is_month_start"] = dt.dt.is_month_start.astype(int)
        X["dow_sin"] = np.sin(2.0 * np.pi * X["dayofweek"] / 7.0)
        X["dow_cos"] = np.cos(2.0 * np.pi * X["dayofweek"] / 7.0)
        X["doy_sin"] = np.sin(2.0 * np.pi * X["dayofyear"] / 365.25)
        X["doy_cos"] = np.cos(2.0 * np.pi * X["dayofyear"] / 365.25)

        # E. Spatial & route geometry features (generalizes to unseen validation cities)
        X["haversine_dist"] = haversine_miles(
            X["pickup_lat"], X["pickup_lon"], X["delivery_lat"], X["delivery_lon"]
        )
        X["circuity_ratio"] = X["distance"] / np.maximum(X["haversine_dist"], 1.0)
        X["detour_miles"] = X["distance"] - X["haversine_dist"]
        X["delta_lat"] = X["delivery_lat"] - X["pickup_lat"]
        X["delta_lon"] = X["delivery_lon"] - X["pickup_lon"]
        X["abs_delta_lat"] = X["delta_lat"].abs()
        X["abs_delta_lon"] = X["delta_lon"].abs()
        X["bearing"] = np.arctan2(X["delta_lon"], X["delta_lat"])
        X["mid_lat"] = 0.5 * (X["pickup_lat"] + X["delivery_lat"])
        X["mid_lon"] = 0.5 * (X["pickup_lon"] + X["delivery_lon"])

        # F. Freight economics & interaction features
        X["log_distance"] = np.log1p(X["distance"])
        X["dist_x_market"] = X["distance"] * X["market_index"]
        X["dist_x_quote"] = X["distance"] * X["quote_signal"]
        X["market_x_quote"] = X["market_index"] * X["quote_signal"]
        X["weight_per_mile"] = X["weight_clean"] / np.maximum(X["distance"], 1.0)
        X["is_heavy_load"] = (X["weight_clean"] >= 40_000).astype(int)
        X["is_short_haul"] = (X["distance"] < 250).astype(int)
        X["equip_base_rpm"] = X["equipment"].astype(str).map(self.equip_med_rpm).fillna(2.15)
        X["equip_base_rate"] = X["distance"] * X["equip_base_rpm"]
        X["equip_market_rate"] = X["equip_base_rate"] * X["market_index"]

        for col in ["equipment", "pickup", "delivery"]:
            X[col] = X[col].astype("category")

        return X
