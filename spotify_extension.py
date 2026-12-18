# %% [markdown]
# # Spotify Song Preference Model
# Predict whether a listener liked a song from its audio features, and compare
# several models fairly (cross-validation on train, one final look at test).
#
# Data: Kaggle "Spotify Song Attributes" (geomack/spotifyclassification).
# Download it yourself and save as data/spotify.csv (don't commit the CSV).

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from sklearn.model_selection import GridSearchCV, cross_validate, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 123
Path("figures").mkdir(exist_ok=True)

# %% [markdown]
# ## 1. Load and split
# Text columns (song title, artist) are dropped: as raw strings they are
# near-unique per row, so they can't be used by these models as-is.

# %%
DATA = Path("data/spotify.csv")
if not DATA.exists():
    raise SystemExit(
        f"{DATA} not found. Download the Kaggle 'Spotify Song Attributes' dataset "
        "(geomack/spotifyclassification) and save it as data/spotify.csv."
    )
df = pd.read_csv(DATA, index_col=0)
df = df.drop(columns=["song_title", "artist"], errors="ignore")

train_df, test_df = train_test_split(df, test_size=0.2, random_state=SEED)
X_train, y_train = train_df.drop(columns="target"), train_df["target"]
X_test, y_test = test_df.drop(columns="target"), test_df["target"]

print(f"{len(train_df)} train / {len(test_df)} test rows")
print("Share of liked songs in train:", round(y_train.mean(), 3))

# %% [markdown]
# ## 2. Compare models with 10-fold cross-validation (train set only)
# The random forest is tuned with a small grid search. Scaling matters for
# logistic regression, so it sits in a pipeline (scaler is fit inside each fold,
# which avoids leaking information from the validation fold).

# %%
rf_search = GridSearchCV(
    RandomForestClassifier(random_state=SEED),
    param_grid={"n_estimators": [100, 300], "max_depth": [4, 6, 8, None]},
    cv=5,
    n_jobs=-1,
)

models = {
    "Dummy (baseline)": DummyClassifier(strategy="most_frequent"),
    "Decision tree (depth 5)": DecisionTreeClassifier(max_depth=5, random_state=SEED),
    "Logistic regression": make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=1000)
    ),
    "Random forest (tuned)": rf_search,
}

rows = []
for name, model in models.items():
    cv = cross_validate(model, X_train, y_train, cv=10, return_train_score=True)
    rows.append(
        {
            "model": name,
            "train_acc": cv["train_score"].mean(),
            "cv_acc": cv["test_score"].mean(),
            "cv_std": cv["test_score"].std(),
        }
    )

results = pd.DataFrame(rows).set_index("model").round(3)
print(results)

# %%
ax = results["cv_acc"].plot.barh(xerr=results["cv_std"], figsize=(7, 3.5))
ax.set_xlabel("10-fold CV accuracy (train set)")
ax.set_ylabel("")
ax.set_title("Model comparison")
plt.tight_layout()
plt.savefig("figures/model_comparison.png", dpi=150)
plt.show()

# %% [markdown]
# ## 3. Pick the best model by CV score, then evaluate on test exactly once
# Choosing by cross-validation (not by test score) keeps the test set honest.

# %%
candidates = results.drop(index="Dummy (baseline)")
best_name = candidates["cv_acc"].idxmax()
best_model = models[best_name].fit(X_train, y_train)
if isinstance(best_model, GridSearchCV):
    print("Best params:", best_model.best_params_)

baseline = models["Dummy (baseline)"].fit(X_train, y_train)
print(f"\nBest by CV: {best_name}")
print(f"Test accuracy: {best_model.score(X_test, y_test):.3f}")
print(f"Baseline test accuracy: {baseline.score(X_test, y_test):.3f}\n")

preds = best_model.predict(X_test)
print(classification_report(y_test, preds, target_names=["disliked", "liked"]))

# %%
ConfusionMatrixDisplay.from_predictions(
    y_test, preds, display_labels=["disliked", "liked"], cmap="Blues"
)
plt.title(f"Confusion matrix: {best_name}")
plt.tight_layout()
plt.savefig("figures/confusion_matrix.png", dpi=150)
plt.show()

# %% [markdown]
# ## 4. What drives the predictions?
# Permutation importance: how much does test accuracy drop when one feature's
# values are shuffled? Works for any model, so it's comparable across choices.

# %%
perm = permutation_importance(
    best_model, X_test, y_test, n_repeats=30, random_state=SEED, n_jobs=-1
)
imp = (
    pd.Series(perm.importances_mean, index=X_test.columns)
    .sort_values()
    .tail(8)
)
imp_err = pd.Series(perm.importances_std, index=X_test.columns)[imp.index]

ax = imp.plot.barh(xerr=imp_err, figsize=(7, 4))
ax.set_xlabel("Drop in test accuracy when feature is shuffled")
ax.set_title("Top features (permutation importance)")
plt.tight_layout()
plt.savefig("figures/feature_importance.png", dpi=150)
plt.show()

# %% [markdown]
# ### Direction of effects (logistic regression coefficients)
# Features are standardized, so coefficients are comparable: positive means
# higher values are associated with a *liked* song, holding the others fixed.

# %%
logreg = models["Logistic regression"].fit(X_train, y_train)
coefs = pd.Series(
    logreg.named_steps["logisticregression"].coef_[0], index=X_train.columns
).sort_values()

ax = coefs.plot.barh(figsize=(7, 5))
ax.axvline(0, color="black", linewidth=0.8)
ax.set_xlabel("Standardized coefficient (log-odds of 'liked')")
ax.set_title("Which audio features push toward 'liked'?")
plt.tight_layout()
plt.savefig("figures/logreg_coefficients.png", dpi=150)
plt.show()

# %% [markdown]
# ## 5. Write-up (fill in from your own results)
# - Which model won on CV, and by how much vs. the baseline and vs. the
#   decision tree? Is the gap bigger than the CV standard deviation?
# - Does the test score match the CV score? If not, why might that be?
# - Which 2-3 features mattered most, and do the logistic regression signs
#   agree with the histograms from the original EDA?
# - Limits: ~2,000 songs from a single listener, so results may not
#   generalize to other people.
