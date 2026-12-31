"""Train, validate and save the recommended song-preference model.

    python train_model.py                      # audio-only model (works for songs by ANY artist)
    python train_model.py --with-artist        # also uses the artist's past like-rate (needs an `artist` column)
    python train_model.py --permutation-test 100   # also check that shuffled labels score at chance

What it does (the protocol the notebook justifies, see docs/FINDINGS.md):
  0. Refuse leaky inputs: no index, id, title or label column, and no artist or song on both sides.
  1. Hold out 20% of ARTISTS as a test set that is touched exactly once, at the end.
  2. Estimate performance with repeated, artist-grouped 5-fold CV on the training artists.
  3. Fit on the training artists, evaluate once on the held-out artists (with a 95% interval).
  4. Refit on ALL the data and save it to models/song_model.joblib for predict.py.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score

from spotify_model.data import FEATURES, artist_disjoint_split, assert_no_overlap, check_features, load_spotify
from spotify_model.evaluation import (cluster_bootstrap_ci, make_splits, permutation_check, precision_at_top,
                                     score)
from spotify_model.models import make_ensemble, make_rf


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=None, help="path to the Kaggle CSV (default: data/spotify.csv or data.csv)")
    ap.add_argument("--out", default="models/song_model.joblib")
    ap.add_argument("--with-artist", action="store_true", help="add the artist's historical like-rate as a feature")
    ap.add_argument("--permutation-test", type=int, default=0, metavar="N",
                    help="also score a random forest on N shuffled copies of the labels (try 100; a few minutes)")
    args = ap.parse_args(argv)

    cols = FEATURES + (["artist"] if args.with_artist else [])
    df = load_spotify(args.data)
    train, test = artist_disjoint_split(df)
    check_features(df[cols], allow_artist=args.with_artist)   # 0. leak guards
    assert_no_overlap(train, test)
    print(f"{len(train)} training songs ({train.artist.nunique()} artists), {len(test)} held-out songs "
          f"({test.artist.nunique()} artists, none shared)")

    # 2. cross-validation on the training artists
    splits = make_splits(train[cols], train.target, train.artist, n_splits=5, repeats=2)
    cv = score(make_ensemble(args.with_artist), train[cols], train.target, splits)
    print(f"artist-grouped CV (10 folds): accuracy {cv['accuracy'].mean():.3f} +/- {cv['accuracy'].std():.3f}, "
          f"ROC AUC {cv['roc_auc'].mean():.3f} +/- {cv['roc_auc'].std():.3f}")

    if args.permutation_test:
        perm_splits = make_splits(train[cols], train.target, train.artist, n_splits=5, repeats=1)
        real, perm, pval = permutation_check(make_rf(args.with_artist), train[cols], train.target, perm_splits,
                                             n_permutations=args.permutation_test, n_jobs=-1)
        print(f"permutation test (random forest, {args.permutation_test} shuffles): real ROC AUC {real:.3f}, "
              f"shuffled {perm.mean():.3f} +/- {perm.std():.3f} (max {perm.max():.3f}), p = {pval:.3f}")

    # 3. one look at the held-out artists
    model = make_ensemble(args.with_artist).fit(train[cols], train.target)
    p = model.predict_proba(test[cols])[:, 1]
    acc, auc = accuracy_score(test.target, p > 0.5), roc_auc_score(test.target, p)
    lo, hi = cluster_bootstrap_ci(test.target, p, test.artist, lambda a, b: accuracy_score(a, b > 0.5))
    print(f"held-out artists: accuracy {acc:.3f} (95% CI {lo:.3f} to {hi:.3f}), ROC AUC {auc:.3f}, "
          f"precision in the top 10% of ranked songs {precision_at_top(test.target, p, 0.10):.3f} "
          f"(base rate {test.target.mean():.3f})")
    if args.with_artist:
        print("note: with --with-artist, songs by artists not seen in training fall back to audio features")

    # 4. refit on everything and save
    final = make_ensemble(args.with_artist).fit(df[cols], df.target)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": final, "columns": cols, "with_artist": args.with_artist}, out)
    print(f"saved {out}  (trained on all {len(df)} songs)")


if __name__ == "__main__":
    main()
