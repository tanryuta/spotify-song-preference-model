"""Score songs with the saved model and print the ones you are most likely to like.

    python predict.py --songs new_songs.csv --top 10
    python predict.py --demo                      # rank the held-out artists' songs and check against the truth

new_songs.csv needs the Spotify audio-feature columns (acousticness, danceability, duration_ms, energy,
instrumentalness, key, liveness, loudness, mode, speechiness, tempo, time_signature, valence). `song_title`
and `artist` are optional labels (and `artist` is required if the model was trained with --with-artist).
"""
from __future__ import annotations

import argparse

import joblib
import pandas as pd

from spotify_model.data import FEATURES, artist_disjoint_split, load_spotify


def rank_songs(bundle: dict, songs: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in bundle["columns"] if c not in songs.columns]
    if missing:
        raise SystemExit(f"missing columns: {missing}")
    out = songs.copy()
    out["like_probability"] = bundle["model"].predict_proba(songs[bundle["columns"]])[:, 1]
    return out.sort_values("like_probability", ascending=False)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="models/song_model.joblib")
    ap.add_argument("--songs", help="CSV of songs to score")
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--demo", action="store_true", help="score the held-out artists' songs and show the real labels")
    args = ap.parse_args(argv)

    bundle = joblib.load(args.model)
    if args.demo:
        # Re-fit on the training artists only, so the demo songs are genuinely unseen.
        from spotify_model.models import make_ensemble
        df = load_spotify()
        train, test = artist_disjoint_split(df)
        cols = bundle["columns"]
        demo_bundle = {"model": make_ensemble(bundle["with_artist"]).fit(train[cols], train.target), "columns": cols}
        ranked = rank_songs(demo_bundle, test)
        top = ranked.head(args.top)
        print(top[["song_title", "artist", "like_probability", "target"]].round(3).to_string(index=False))
        print(f"\n{int(top.target.sum())} of the top {args.top} were actually liked "
              f"(overall, {test.target.mean():.0%} of these songs were liked)")
        return
    if not args.songs:
        raise SystemExit("give --songs FILE.csv, or use --demo")
    ranked = rank_songs(bundle, pd.read_csv(args.songs))
    label = [c for c in ("song_title", "artist") if c in ranked.columns]
    print(ranked.head(args.top)[label + ["like_probability"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
