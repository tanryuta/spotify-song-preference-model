"""Loading the Kaggle "Spotify Song Attributes" data and splitting it the way the study recommends."""
from __future__ import annotations

from pathlib import Path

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
