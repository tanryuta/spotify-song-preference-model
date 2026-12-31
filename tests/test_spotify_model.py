"""Tests for the validation protocol and preprocessing choices (run: python -m unittest discover -s tests)."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from spotify_model.data import (FEATURES, artist_disjoint_split, assert_no_overlap, check_features, find_data,
                                load_spotify)
from spotify_model.evaluation import (cluster_bootstrap_ci, corrected_diff, make_splits, permutation_check,
                                     precision_at_top)
from spotify_model.models import make_ensemble
from spotify_model.preprocessing import KINDS, audio_flags, log_eps, make_preprocessor
from predict import rank_songs


def toy_frame(n=240, n_artists=60, seed=0):
    """Small synthetic stand-in with the same columns, so most tests do not need the Kaggle file."""
    rng = np.random.RandomState(seed)
    df = pd.DataFrame({
        "acousticness": rng.beta(0.5, 2, n), "danceability": rng.uniform(0.2, 0.95, n),
        "duration_ms": rng.lognormal(12.3, 0.3, n).astype(int), "energy": rng.uniform(0.1, 1, n),
        "instrumentalness": np.where(rng.rand(n) < 0.7, 0.0, rng.beta(0.5, 1, n)),
        "key": rng.randint(0, 12, n), "liveness": rng.beta(1, 5, n), "loudness": rng.normal(-7, 3, n),
        "mode": rng.randint(0, 2, n), "speechiness": rng.beta(1, 12, n), "tempo": rng.normal(120, 25, n),
        "time_signature": rng.choice([3.0, 4.0, 5.0], n, p=[.05, .9, .05]), "valence": rng.uniform(0, 1, n),
        "artist": [f"artist {i % n_artists}" for i in range(n)], "song_title": [f"song {i}" for i in range(n)],
    })
    df["target"] = ((df.danceability + df.energy - 2 * df.instrumentalness + rng.normal(0, .3, n)) > 0.9).astype(int)
    return df


class Splitting(unittest.TestCase):
    def test_artist_disjoint_split_shares_no_artist(self):
        train, test = artist_disjoint_split(toy_frame())
        self.assertEqual(set(train.artist) & set(test.artist), set())
        self.assertGreater(len(test), 0)

    def test_grouped_cv_never_puts_an_artist_in_both_train_and_test_folds(self):
        df = toy_frame()
        for a, b in make_splits(df[FEATURES], df.target, df.artist, n_splits=5, repeats=2):
            self.assertEqual(set(df.artist.iloc[a]) & set(df.artist.iloc[b]), set())

    def test_every_fold_set_covers_every_row_exactly_once_per_repeat(self):
        df = toy_frame()
        splits = make_splits(df[FEATURES], df.target, df.artist, n_splits=5, repeats=2)
        for r in range(2):
            test_rows = np.concatenate([b for _, b in splits[r * 5:(r + 1) * 5]])
            self.assertEqual(sorted(test_rows), list(range(len(df))))


class Preprocessing(unittest.TestCase):
    def test_log_eps_keeps_zero_apart_from_tiny_positive_values(self):
        # log1p would map 0 and 0.01 to nearly the same number; log(x + 0.001) separates them clearly
        self.assertGreater(log_eps([0.01])[0] - log_eps([0.0])[0], 2.0)
        self.assertLess(np.log1p(0.01) - np.log1p(0.0), 0.02)

    def test_audio_flags_use_the_documented_thresholds(self):
        out = audio_flags(np.array([[0.6, 0.2, 0.1], [0.4, 0.5, 0.9]]))
        self.assertEqual(out.tolist(), [[1, 0, 0], [0, 1, 1]])

    def test_every_preprocessor_outputs_finite_numbers(self):
        df = toy_frame()
        for kind in KINDS:
            out = make_preprocessor(kind).fit_transform(df[FEATURES])
            self.assertTrue(np.isfinite(out).all(), kind)

    def test_score_refits_the_whole_pipeline_inside_every_fold(self):
        """No leakage: scores from score() must equal a hand-written loop that fits the scaler,
        log transform and model on the TRAINING rows of each fold only."""
        from sklearn.base import clone
        from sklearn.linear_model import LogisticRegression
        from spotify_model.evaluation import score
        df = toy_frame()
        X, y = df[FEATURES], df.target
        pipe = make_pipeline(make_preprocessor("log_scale_no_cats"), LogisticRegression(max_iter=2000))
        splits = make_splits(X, y, df.artist, n_splits=4, repeats=1)
        got = score(pipe, X, y, splits, scoring=("accuracy",))["accuracy"]
        manual = [(clone(pipe).fit(X.iloc[a], y.iloc[a]).predict(X.iloc[b]) == y.iloc[b]).mean() for a, b in splits]
        np.testing.assert_allclose(got, manual)

    def test_preprocessors_are_returned_unfitted(self):
        for kind in KINDS:
            self.assertFalse(hasattr(make_preprocessor(kind), "transformers_"), kind)   # fitting happens inside CV

    def test_random_forest_is_indifferent_to_scaling(self):
        df = toy_frame()
        X, y = df[FEATURES], df.target
        preds = {}
        for kind in ("raw", "scale"):
            m = make_pipeline(make_preprocessor(kind), RandomForestClassifier(60, random_state=0)).fit(X.iloc[:160], y.iloc[:160])
            preds[kind] = m.predict(X.iloc[160:])
        self.assertTrue((preds["raw"] == preds["scale"]).all())


class Models(unittest.TestCase):
    def test_ensemble_gives_valid_probabilities(self):
        df = toy_frame()
        m = make_ensemble().fit(df[FEATURES].iloc[:180], df.target.iloc[:180])
        p = m.predict_proba(df[FEATURES].iloc[180:])
        self.assertEqual(p.shape, (60, 2))
        self.assertTrue(np.allclose(p.sum(axis=1), 1.0))
        self.assertTrue(((p >= 0) & (p <= 1)).all())

    def test_artist_aware_model_still_scores_songs_by_unseen_artists(self):
        df = toy_frame()
        cols = FEATURES + ["artist"]
        m = make_ensemble(use_artist=True).fit(df[cols].iloc[:180], df.target.iloc[:180])
        new = df[cols].iloc[180:].copy()
        new["artist"] = "an artist the model has never seen"
        p = m.predict_proba(new)[:, 1]
        self.assertTrue(np.isfinite(p).all())

    def test_rank_songs_sorts_by_probability_descending(self):
        df = toy_frame()
        bundle = {"model": make_ensemble().fit(df[FEATURES], df.target), "columns": FEATURES}
        ranked = rank_songs(bundle, df.iloc[:40])
        self.assertTrue(ranked["like_probability"].is_monotonic_decreasing)


class Statistics(unittest.TestCase):
    def test_corrected_standard_error_is_wider_than_the_naive_one(self):
        d = np.array([0.02, 0.01, 0.03, -0.01, 0.02, 0.0, 0.01, 0.03, 0.02, 0.01, 0.0, 0.02, 0.01, 0.02, 0.03])
        mean, se = corrected_diff(d, np.zeros_like(d))
        naive = d.std(ddof=1) / np.sqrt(len(d))
        self.assertAlmostEqual(mean, d.mean())
        self.assertGreater(se, naive)

    def test_precision_at_top_fraction(self):
        y = np.array([1, 1, 0, 1, 0, 0, 0, 0, 0, 0])
        p = np.array([.9, .8, .7, .6, .5, .4, .3, .2, .1, .0])
        self.assertAlmostEqual(precision_at_top(y, p, 0.2), 1.0)      # top 2 are both liked
        self.assertAlmostEqual(precision_at_top(y, p, 0.5), 0.6)      # top 5: 3 of 5

    def test_bootstrap_interval_brackets_the_point_estimate(self):
        rng = np.random.RandomState(1)
        groups = np.repeat(np.arange(80), 3)
        y = rng.randint(0, 2, len(groups))
        p = np.clip(0.5 + (y - 0.5) * 0.4 + rng.normal(0, 0.25, len(y)), 0, 1)   # noisy, so accuracy is not 100%
        acc = lambda a, b: float(np.mean((b > .5) == a))
        lo, hi = cluster_bootstrap_ci(y, p, groups, acc, n_boot=300)
        self.assertLess(lo, acc(y, p))
        self.assertGreater(hi, acc(y, p))
        self.assertLess(hi - lo, 0.3)                      # an interval, not the whole range


class LeakGuards(unittest.TestCase):
    """The leaks behind most inflated public scores on this dataset: row order, ids, titles, shared artists."""

    def test_check_features_accepts_the_audio_features(self):
        check_features(toy_frame()[FEATURES])
        check_features(toy_frame()[FEATURES + ["artist"]], allow_artist=True)

    def test_check_features_rejects_index_id_title_and_label_columns(self):
        df = toy_frame()
        df["Unnamed: 0"] = np.arange(len(df))
        df["song_id"] = df.song_title
        for col in ("Unnamed: 0", "song_title", "song_id", "target"):
            with self.assertRaises(ValueError, msg=col):
                check_features(df[FEATURES + [col]])

    def test_check_features_rejects_artist_unless_allowed(self):
        with self.assertRaises(ValueError):
            check_features(toy_frame()[FEATURES + ["artist"]])

    def test_check_features_rejects_row_order_under_any_name(self):
        df = toy_frame()[FEATURES].copy()
        df["track_number"] = np.random.RandomState(0).permutation(len(df))
        with self.assertRaises(ValueError):
            check_features(df)

    def test_row_order_alone_predicts_a_label_sorted_file(self):
        """Why the guard exists: sort a file by label, as the Kaggle CSV is, and the row number scores ~100%."""
        df = toy_frame().sort_values("target", ascending=False).reset_index(drop=True)
        X = pd.DataFrame({"row": np.arange(len(df))})
        splits = make_splits(X, df.target, df.artist, n_splits=4, repeats=1)
        from spotify_model.evaluation import score
        acc = score(RandomForestClassifier(50, random_state=0), X, df.target, splits, scoring=("accuracy",))
        self.assertGreater(acc["accuracy"].mean(), 0.95)

    def test_assert_no_overlap_catches_a_shared_artist_or_song(self):
        df = toy_frame()
        df["song_id"] = df.song_title + " | " + df.artist
        train, test = artist_disjoint_split(df)
        assert_no_overlap(train, test)
        with self.assertRaises(AssertionError):
            assert_no_overlap(train, pd.concat([test, train.iloc[:1]]))

    def test_permutation_check_puts_shuffled_labels_at_chance(self):
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        df = toy_frame(n=300, n_artists=100)
        X, y = df[FEATURES], df.target
        splits = make_splits(X, y, df.artist, n_splits=5, repeats=1)
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        real, perm, p = permutation_check(model, X, y, splits, n_permutations=30)
        self.assertGreater(real, 0.75)                    # the toy label is learnable
        self.assertLess(abs(perm.mean() - 0.5), 0.05)     # shuffled labels score at chance
        self.assertLess(p, 0.05)


@unittest.skipUnless(any(Path(p).exists() for p in ("data/spotify.csv", "data.csv", "data/data.csv")),
                     "Kaggle CSV not present")
class RealData(unittest.TestCase):
    def test_dataset_loads_with_expected_shape_and_balance(self):
        df = load_spotify()
        self.assertEqual(df.shape[0], 2017)
        self.assertTrue(set(FEATURES) <= set(df.columns))
        self.assertAlmostEqual(df.target.mean(), 0.506, places=2)
        self.assertEqual(int(df.isna().sum().sum()), 0)

    def test_the_csv_is_sorted_by_label_so_its_index_must_stay_out(self):
        raw = pd.read_csv(find_data())
        index_col = raw.columns[0]
        self.assertTrue(raw.target.is_monotonic_decreasing)          # all liked rows come first
        with self.assertRaises(ValueError):
            check_features(raw[FEATURES + [index_col]])
        check_features(load_spotify()[FEATURES])                    # the loader drops it

    def test_held_out_split_shares_no_artist_or_song(self):
        train, test = artist_disjoint_split(load_spotify())
        assert_no_overlap(train, test)


if __name__ == "__main__":
    unittest.main()
