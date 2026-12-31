# Spotify Song Preference Model

Predicting whether a listener liked a song from its Spotify audio features, and
comparing several models fairly with cross-validation. The second half of the project
studies **how to preprocess, train and validate** the model so that its score means what it
claims to mean.

## Data
Kaggle's [Spotify Song Attributes](https://www.kaggle.com/geomack/spotifyclassification)
dataset (2,017 songs, binary `target` = liked or not). Download it and save it as
`data/spotify.csv` (the CSV is not included in this repo; `data/` is git-ignored).

## Approach
**1. Baseline comparison (`spotify_extension.py`)**
- 80/20 train/test split (`random_state=123`); text columns (song title, artist) dropped
- 10-fold cross-validation on the training set for four models: majority-class
  baseline, decision tree (depth 5), logistic regression, and a tuned random forest
- Best model chosen by CV score, then evaluated once on the test set
- Interpretation with permutation importance and logistic regression coefficients

**2. Preprocessing and validation study (`notebooks/01_preprocessing_and_validation.ipynb`)**
- Validation grouped by **artist**, so scores describe songs by artists the model has never seen
- 11 preprocessing variants compared on identical folds, with paired, corrected standard errors
- Nested cross-validation for five model families, then a soft-vote ensemble
- Feature ablation, learning curve, calibration, ranking quality, and a one-time test on held-out artists
- Full write-up with the reasoning: [`docs/FINDINGS.md`](docs/FINDINGS.md)

## Results

**Baseline comparison** (random split, as in `spotify_extension.py`):

| Model | CV accuracy |
|---|---|
| Baseline | 0.508 |
| Decision tree | 0.712 |
| Logistic regression | 0.653 |
| Random forest (tuned) | 0.782 |

Test accuracy of the selected model: 0.772  (baseline: 0.498)

![Model comparison](figures/model_comparison.png)
![Feature importance](figures/feature_importance.png)

**Stricter evaluation: songs by artists the model never saw** (377 songs, 269 artists; 95% intervals resample whole artists):

| Model | Test accuracy | ROC AUC |
|---|---|---|
| Majority-class baseline | 0.451 | 0.500 |
| Logistic regression + scaling | 0.674 (0.622 to 0.722) | 0.713 |
| Decision tree, depth 5 | 0.727 (0.671 to 0.774) | 0.786 |
| SVM (log + scale) | 0.788 (0.741 to 0.835) | 0.851 |
| Random forest | 0.785 (0.735 to 0.834) | 0.857 |
| **Soft-vote ensemble** (SVM + forest + boosting) | **0.775** (0.726 to 0.821) | **0.860** |

The top models are statistically tied on 377 songs (the interval is about ±4.7 points); the ensemble is
preferred because it ranks songs better in cross-validation (ROC AUC 0.853 vs 0.841 to 0.843). Among the 10% of
held-out songs it ranks highest, 97% were liked (37 songs; the base rate is 55%).

![Validation schemes](figures/02_validation_schemes.png)
![Preprocessing ablation](figures/03_preprocessing_ablation.png)

**Key findings**
- **Validation design matters as much as the model.** Under random cross-validation, adding the artist as a feature
  raised logistic regression by 16 points; when artists were held out it changed nothing. The gain was recognising artists.
- **Preprocessing helps only the models that need it.** Scaling is essential for SVM and kNN (without it SVM drops 17 points)
  and a log transform of skewed features adds about 4 more; random forests and boosting are unaffected.
- **The CSV is sorted by label**, so its unnamed index column predicts `target` perfectly. `train_model.py` refuses index,
  id, title and label columns and any artist or song shared between train and test, and a permutation test puts
  shuffled labels at chance (ROC AUC 0.499 ± 0.019 over 100 shuffles, against 0.845 on the real labels).
- **A few features carry the signal** (`instrumentalness` most of all); key, mode, time signature and song-title words add nothing.

**Limitations:** one listener's preferences, ~2,000 songs; results may not generalize to other
people. Differences smaller than about 4 points between the top models are not evidence.

## Run it
```bash
pip install -r requirements.txt
python spotify_extension.py                 # the baseline comparison; charts go to figures/
python train_model.py                       # validate with artist-grouped CV, test once, save models/song_model.joblib
python train_model.py --with-artist         # optional mode that also uses the artist's past like-rate
python train_model.py --permutation-test 100  # also check that shuffled labels score at chance (a few minutes)
python predict.py --demo                    # rank held-out songs and compare with the real labels
python predict.py --songs new_songs.csv     # rank your own candidates (audio-feature columns required)
python -m unittest discover -s tests        # tests
jupyter notebook notebooks/                 # the full study (about 5 minutes on one CPU from a clean start; results are cached in .cache/)
```

## Project layout
```
spotify_extension.py          original baseline comparison
spotify_model/                data loading and artist-held-out split, 11 preprocessing variants, validation helpers, models
train_model.py, predict.py    train / validate / save, and rank songs with the saved model
notebooks/                    the preprocessing and validation study (executed, with outputs)
docs/FINDINGS.md              the findings and the reasoning behind each decision
docs/results.json             every number quoted in the findings
tests/                        validation protocol, preprocessing and statistics tests
```

## Tech
Python, pandas, scikit-learn, matplotlib, SciPy
