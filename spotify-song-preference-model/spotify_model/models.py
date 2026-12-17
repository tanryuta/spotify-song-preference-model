"""The models the study ends up recommending, plus the baselines they are compared with."""
from __future__ import annotations

import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, TargetEncoder
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from .data import FEATURES, SEED
from .preprocessing import make_preprocessor


def _target_encoder():
    """Cross-fitted target encoding of the artist (each row is encoded using folds that exclude it).

    scikit-learn 1.9 deprecated TargetEncoder(random_state=...) in favour of passing a CV splitter,
    so choose whichever form the installed version supports.
    """
    major_minor = tuple(int(x) for x in sklearn.__version__.split(".")[:2])
    if major_minor >= (1, 9):
        return TargetEncoder(target_type="binary", smooth="auto", cv=KFold(5, shuffle=True, random_state=SEED))
    return TargetEncoder(target_type="binary", smooth="auto", cv=5, random_state=SEED)


target_encoder = _target_encoder


def _pre(kind: str, scale_artist: bool, use_artist: bool):
    """Audio preprocessing, optionally plus a leakage-safe encoding of the artist's past like-rate."""
    audio = make_preprocessor(kind)
    if not use_artist:
        return audio
    te = _target_encoder()
    artist = make_pipeline(te, StandardScaler()) if scale_artist else te
    return ColumnTransformer([("audio", audio, FEATURES), ("artist", artist, ["artist"])])


def make_svm(use_artist: bool = False):
    # Platt-scaled probabilities via CalibratedClassifierCV (SVC(probability=True) is deprecated in 1.9)
    svc = CalibratedClassifierCV(SVC(C=3, gamma=0.06, random_state=SEED), method="sigmoid", cv=5, ensemble=False)
    return make_pipeline(_pre("log_scale_no_cats", True, use_artist), svc)


def make_rf(use_artist: bool = False):
    return make_pipeline(_pre("raw", False, use_artist),
                         RandomForestClassifier(300, max_features="sqrt", min_samples_leaf=2, random_state=SEED))


def make_hgb(use_artist: bool = False):
    return make_pipeline(_pre("raw", False, use_artist),
                         HistGradientBoostingClassifier(learning_rate=0.04, max_leaf_nodes=12, min_samples_leaf=15,
                                                        l2_regularization=1.0, max_iter=200, random_state=SEED))


def make_ensemble(use_artist: bool = False):
    """Soft-vote ensemble (average predicted probabilities) of SVM + random forest + gradient boosting.

    use_artist=False : audio features only; works for ANY song, including by unseen artists.
    use_artist=True  : also uses the artist's historical like-rate; needs an `artist` column.
    """
    return VotingClassifier([("svm", make_svm(use_artist)), ("rf", make_rf(use_artist)), ("hgb", make_hgb(use_artist))],
                            voting="soft")


def baselines():
    """The comparison models from the original homework and spotify_extension.py."""
    return {
        "Dummy (majority class)": DummyClassifier(strategy="most_frequent"),
        "Decision tree, depth 5 (hw2)": DecisionTreeClassifier(max_depth=5, random_state=SEED),
        "Logistic regression + StandardScaler": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "Random forest, no preprocessing": RandomForestClassifier(300, random_state=SEED),
    }
