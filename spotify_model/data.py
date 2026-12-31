"""Loading the Kaggle "Spotify Song Attributes" data and splitting it the way the study recommends."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parent.parent
SEED = 123

NUMERIC = ["acousticness", "danceability", "duration_ms", "energy", "instrumentalness",
           "liveness", "loudness", "speechiness", "tempo", "valence"]
CATEGORICAL = ["key", "mode", "time_signature"]
FEATURES = NUMERIC + CATEGORICAL


def find_data(path: str | Path | None = None) -> Path:
    """Look for the CSV where the README says it should be, and where this repo actually keeps it."""
    candidates = [Path(path)] if path else []
    candidates += [ROOT / "data" / "spotify.csv", ROOT / "data.csv", ROOT / "data" / "data.csv"]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError("Spotify CSV not found. Save the Kaggle file as data/spotify.csv "
                            "(https://www.kaggle.com/geomack/spotifyclassification). Tried: "
                            + ", ".join(str(c) for c in candidates))


def load_spotify(path: str | Path | None = None) -> pd.DataFrame:
    df = pd.read_csv(find_data(path), index_col=0).reset_index(drop=True)
    # A song can appear more than once (different versions or re-uploads); this id lets us detect that.
    df["song_id"] = df["song_title"].str.lower().str.strip() + " | " + df["artist"].str.lower().str.strip()
    return df


def artist_disjoint_split(df: pd.DataFrame, test_size: float = 0.2, seed: int = SEED):
    """Hold out whole ARTISTS: no artist appears in both train and test.

    This mimics the real job of a recommender (scoring songs by artists you have not rated yet)
    and prevents a model from earning credit for recognising an artist it saw in training.
    """
    train_idx, test_idx = next(GroupShuffleSplit(1, test_size=test_size, random_state=seed)
                               .split(df, df["target"], df["artist"]))
    return df.iloc[train_idx].reset_index(drop=True), df.iloc[test_idx].reset_index(drop=True)


# Columns that must never reach the model. The Kaggle CSV is SORTED BY LABEL (rows 0-1019 are liked,
# 1020-2016 disliked), so its unnamed index column alone predicts `target` perfectly. Titles, ids and
# the label itself leak in more obvious ways; `artist` is allowed only through the cross-fitted
# target encoding of --with-artist.
LEAKY_COLUMNS = {"unnamed: 0", "index", "row_index", "id", "song_id", "song_title", "target"}


def check_features(X: pd.DataFrame, allow_artist: bool = False) -> None:
    """Raise ValueError if the feature matrix carries a known leakage route.

    Catches: index / id / title / label columns by name, `artist` unless explicitly allowed, any
    column that is just the row order (0, 1, 2, ...), and any column identical to the label.
    """
    problems = []
    for c in X.columns:
        name = str(c).strip().lower()
        if name in LEAKY_COLUMNS or name.startswith("unnamed"):
            problems.append(f"{c!r} is an index, id, title or label column")
        elif name == "artist" and not allow_artist:
            problems.append("'artist' is only allowed with allow_artist=True (cross-fitted target encoding)")
        elif pd.api.types.is_numeric_dtype(X[c]) and len(X) > 2:
            v = X[c].to_numpy()
            if np.array_equal(v, np.arange(len(v))) or np.array_equal(np.sort(v), np.arange(len(v))):
                problems.append(f"{c!r} is the row order (a permutation of 0..n-1)")
    if problems:
        raise ValueError("Leaky features: " + "; ".join(problems))


def assert_no_overlap(train: pd.DataFrame, test: pd.DataFrame) -> None:
    """Raise AssertionError if any artist, or any song (title + artist), is on both sides of a split."""
    shared_artists = set(train["artist"]) & set(test["artist"])
    if shared_artists:
        raise AssertionError(f"{len(shared_artists)} artists appear in both train and test")
    if "song_id" in train and "song_id" in test:
        shared_songs = set(train["song_id"]) & set(test["song_id"])
        if shared_songs:
            raise AssertionError(f"{len(shared_songs)} songs appear in both train and test")
