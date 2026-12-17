"""Preprocessing variants compared in the study; each is a ColumnTransformer.

Everything here is fitted INSIDE a scikit-learn Pipeline, so scalers, power transforms and
encoders only ever see the training fold during cross-validation (no leakage).
"""
from __future__ import annotations

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import (FunctionTransformer, OneHotEncoder, PowerTransformer,
                                   QuantileTransformer, RobustScaler, StandardScaler)

from .data import FEATURES, NUMERIC

SKEWED = ["acousticness", "instrumentalness", "liveness", "speechiness", "duration_ms"]
SYMMETRIC = [c for c in NUMERIC if c not in SKEWED]      # danceability, energy, loudness, tempo, valence
OHE_COLS = ["key", "time_signature"]                      # nominal categories (mode is already 0/1)

KINDS = ["raw", "scale", "scale_ohe", "scale_drop_cats", "log1p_scale_ohe", "log_scale_ohe",
         "yeo_ohe", "quantile_ohe", "robust_ohe", "log_scale_ohe_flags", "log_scale_no_cats"]


def log_eps(x):
    """log(x + 0.001). The small offset keeps exact zeros distinct from tiny positive values:
    instrumentalness is 0 for most songs, and log1p would squash 0 and 0.01 together."""
    return np.log(np.asarray(x, dtype=float) + 1e-3)


def audio_flags(x):
    """Binary flags at the thresholds Spotify documents (instrumental > 0.5, spoken word > 0.33, live > 0.8)."""
    x = np.asarray(x, dtype=float)       # columns: instrumentalness, speechiness, liveness
    return np.c_[x[:, 0] > 0.5, x[:, 1] > 0.33, x[:, 2] > 0.8].astype(float)


def _ohe():
    return OneHotEncoder(handle_unknown="ignore", sparse_output=False)


def make_preprocessor(kind: str) -> ColumnTransformer:
    log_tf = FunctionTransformer(log_eps, feature_names_out="one-to-one")
    log1p_tf = FunctionTransformer(np.log1p, feature_names_out="one-to-one")
    if kind == "raw":                          # nothing: only fine for tree-based models
        return ColumnTransformer([("all", "passthrough", FEATURES)])
    if kind == "scale":
        return ColumnTransformer([("all", StandardScaler(), FEATURES)])
    if kind == "scale_ohe":
        return ColumnTransformer([("num", StandardScaler(), NUMERIC + ["mode"]), ("cat", _ohe(), OHE_COLS)])
    if kind == "scale_drop_cats":
        return ColumnTransformer([("num", StandardScaler(), NUMERIC)])
    if kind == "log1p_scale_ohe":
        return ColumnTransformer([("skew", make_pipeline(log1p_tf, StandardScaler()), SKEWED),
                                  ("sym", StandardScaler(), SYMMETRIC + ["mode"]), ("cat", _ohe(), OHE_COLS)])
    if kind == "log_scale_ohe":
        return ColumnTransformer([("skew", make_pipeline(log_tf, StandardScaler()), SKEWED),
                                  ("sym", StandardScaler(), SYMMETRIC + ["mode"]), ("cat", _ohe(), OHE_COLS)])
    if kind == "yeo_ohe":
        return ColumnTransformer([("num", PowerTransformer(method="yeo-johnson"), NUMERIC + ["mode"]), ("cat", _ohe(), OHE_COLS)])
    if kind == "quantile_ohe":
        return ColumnTransformer([("num", QuantileTransformer(n_quantiles=200, output_distribution="normal", random_state=0),
                                   NUMERIC + ["mode"]), ("cat", _ohe(), OHE_COLS)])
    if kind == "robust_ohe":
        return ColumnTransformer([("num", RobustScaler(), NUMERIC + ["mode"]), ("cat", _ohe(), OHE_COLS)])
    if kind == "log_scale_ohe_flags":
        return ColumnTransformer([("skew", make_pipeline(log_tf, StandardScaler()), SKEWED),
                                  ("sym", StandardScaler(), SYMMETRIC + ["mode"]), ("cat", _ohe(), OHE_COLS),
                                  ("flags", FunctionTransformer(audio_flags), ["instrumentalness", "speechiness", "liveness"])])
    if kind == "log_scale_no_cats":            # the recommended recipe for scale-sensitive models
        return ColumnTransformer([("skew", make_pipeline(log_tf, StandardScaler()), SKEWED),
                                  ("sym", StandardScaler(), SYMMETRIC)])
    raise ValueError(f"unknown preprocessing kind: {kind!r}")
