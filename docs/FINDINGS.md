# Findings: how to preprocess, train and validate the song-preference model

Everything below comes from [`notebooks/01_preprocessing_and_validation.ipynb`](../notebooks/01_preprocessing_and_validation.ipynb) (seeded, reproducible; raw numbers in [`results.json`](results.json)). The notebook explains each experiment; this page is the summary plus the reasoning, written so you can explain it in an interview.

**Dataset:** Kaggle "Spotify Song Attributes": 2,017 songs by 1,343 artists, 13 audio features, label `target` = liked (50.6%) or disliked, from one listener.

## 1. The recipe, in one table

| Step | Do this | Why (short) |
| --- | --- | --- |
| **Split** | Hold out **20% of artists** as a test set; use it once | A recommender scores songs by artists it has not seen |
| **Validate** | Repeated 5-fold CV **grouped by artist** on the training artists | Random folds reward recognising artists (see section 3) |
| **Duplicates** | Drop repeated songs (same title + artist) | Removes a leakage route; changes little (section 6) |
| **Preprocess for SVM / kNN** | `log(x + 0.001)` on 5 skewed features, then scale all; drop key, mode, time signature | Biggest gain for these models; categoricals add nothing |
| **Preprocess for logistic regression** | Quantile transform to normal | Best for a linear model (but it stays weak) |
| **Preprocess for trees** | Nothing | Trees ignore monotonic transforms (section 5) |
| **Features** | Audio features only | Title words and artist do not help for new artists |
| **Model** | Soft-vote ensemble: SVM + random forest + gradient boosting | Statistically tied individually, but the ensemble ranks songs better |
| **Tuning** | Mid-range hyperparameters; do not over-tune | The optimum is flat (section 4) |
| **Report** | Accuracy **and** ROC AUC with intervals; precision among top-ranked songs | A recommender cares about ranking |

## 2. What the final model achieves

On **377 songs by 269 artists the model never saw** (one look, after all decisions were made). Intervals come from a bootstrap that resamples whole artists.

| Model | Test accuracy | 95% interval | ROC AUC |
| --- | --- | --- | --- |
| Majority-class baseline | 0.451 | 0.381 to 0.528 | 0.500 |
| Logistic regression + scaling (the original script) | 0.674 | 0.622 to 0.722 | 0.713 |
| Decision tree, depth 5 (homework 2) | 0.727 | 0.671 to 0.774 | 0.786 |
| Gradient boosting | 0.748 | 0.702 to 0.793 | 0.840 |
| **Soft-vote ensemble (recommended)** | **0.775** | 0.726 to 0.821 | **0.860** |
| Random forest | 0.785 | 0.735 to 0.834 | 0.857 |
| Random forest, no preprocessing | 0.788 | 0.737 to 0.835 | 0.859 |
| SVM (log + scale) | 0.788 | 0.741 to 0.835 | 0.851 |

**Read this honestly.** The interval is about ±4.7 points, so the ensemble, SVM and both random forests **cannot be told apart** on this test set; the ensemble is not "the winner" here, it is the model with the strongest cross-validated AUC (section 7). What is clear is the distance from the starting points: about 10 points above logistic regression and about 5 above the depth-5 tree.

**Ranking (what a recommender uses):** among the 10% of test songs the model ranks highest (37 songs), 97% were liked, against a base rate of 55%. On out-of-fold predictions over the training artists the same number is 92% (base rate 50%), a 1.9x lift. The 37-song figure is a small sample; say "over 90%", not "97%".

**Calibration:** predicted probabilities are close to the observed like-rates, slightly under-confident at the extremes (the lowest bucket predicts 14%, actual 7%). Ranking does not depend on calibration.

## 3. Validation: the decision that matters most

In a random k-fold, songs by the same artist appear on both sides of the split. Because this listener's taste is so artist-specific (e.g. 0 of 10 for one boy band, 12 of 12 for one electronic act), a model that merely recognises artists looks excellent.

Accuracy of the same models under three validation schemes (10 folds, training artists only):

| Model and features | A. random | B. random, song never split | C. grouped by artist |
| --- | --- | --- | --- |
| Random forest, audio only | 0.780 | 0.770 | 0.759 |
| Random forest, audio + artist history | 0.849 | 0.851 | 0.743 |
| Logistic regression, audio only | 0.654 | 0.654 | 0.654 |
| Logistic regression, audio + artist history | 0.815 | 0.815 | 0.649 |

- With audio alone the schemes agree within about 2 points, so the audio signal does carry over to new artists.
- Adding the artist raises logistic regression by **16 points** under random CV and by **-0.5 points** when artists are held out. The "gain" was the model recognising artists.
- Repeated songs (scheme B) add only a point or so of optimism.

**Rule:** the validation folds must look like the situation the model will face. Here that is "new artist", so the folds are grouped by artist.

## 4. Training: tuning, and why not to over-do it

Nested cross-validation (outer folds measure, inner folds tune) with artist-grouped folds:

| Model | Accuracy | ROC AUC |
| --- | --- | --- |
| SVM, log + scale | 0.768 | 0.841 |
| Gradient boosting | 0.757 | 0.833 |
| Random forest | 0.753 | 0.843 |
| kNN, quantile | 0.726 | 0.809 |
| Logistic regression, quantile | 0.681 | 0.743 |

The top three are within about 1.5 points while the fold-to-fold spread is about 3 points: **statistically tied**. The chosen hyperparameters also jump around from fold to fold (the SVM's best `C` ranged from 0.9 to 82.6), which means the optimum is flat and more tuning would be fitting noise. Use sensible mid-range values: SVM `C=3, gamma=0.06`; forest 300 trees with `min_samples_leaf=2`; boosting `learning_rate=0.04`, 12 leaves.

Logistic regression is clearly worse because the relationship between audio features and taste is not linear.

## 5. Preprocessing: what helps whom

Paired comparison over 15 artist-grouped folds; "SE" is the Nadeau-Bengio corrected standard error. A change counts only if it is more than about 2 SE.

| Model | Best variant | Gain over plain scaling | Notes |
| --- | --- | --- | --- |
| SVM | `log(x+0.001)` + scale (simplest within 1 SE of the best) | +3.6 points (SE 1.4) | No scaling at all: **-16.7 points** |
| kNN | `log(x+0.001)` + scale | +4.5 points (SE 1.8) | No scaling at all: -11.1 points |
| Logistic regression | quantile transform | +2.9 points (SE 1.8) | Weak whatever you do |
| Random forest, gradient boosting | nothing | none | Spread across 3 preprocessings: at most 0.6 points (noise) |

Why each step helps:

- **Scaling.** `duration_ms` is in the hundreds of thousands while most features are between 0 and 1. A distance-based model (SVM kernel, kNN) sees only duration unless every feature is put on a common scale.
- **Log transform with an offset.** `instrumentalness` is exactly 0 for most songs, `speechiness`, `acousticness` and `liveness` pile up near 0. `log(x + 0.001)` spreads that region out and keeps true zeros distinct from tiny values. `log1p` does almost nothing here because the values are already below 1.
- **Dropping key, mode and time signature.** Removing them changes accuracy by 0.000 to 0.002. One-hot encoding them adds columns without information.
- **Not worth it:** robust scaling, Yeo-Johnson for the SVM, and flags at Spotify's documented thresholds (instrumental above 0.5, spoken word above 0.33, live above 0.8) all failed to beat the simpler recipes.
- **No resampling.** The classes are balanced (50.6% liked), so accuracy is a fair metric.

## 6. What carries the signal

- Dropping a single feature from the SVM: **`instrumentalness` costs 4.1 points**, `danceability` 1.5, `loudness` 1.2, `energy` 1.1; the other six cost under 1 point each (within noise). Songs with vocals vs. instrumental tracks are the single clearest divider of this listener's taste.
- **Song-title words** (320-word vocabulary): -0.8 points, not significant. Leave them out.
- **Repeated songs** (30 repeated rows in the training songs): removing them changes accuracy by -0.6 points, within noise. Remove them anyway as hygiene.

## 7. The ensemble, and what more data would do

- Averaging the three models' probabilities raises ROC AUC from 0.841 to 0.853 (a gain of 0.009 to 0.012, about 3 standard errors) while the accuracy gain (0.4 to 0.8 points) is not significant. That is the reason for the ensemble: it ranks songs better.
- **Learning curve:** AUC rises from 0.80 at 262 songs to 0.84 at 1,311 songs, and the last 263 songs add only +0.005. More ratings help slowly; new *features* (genre, release year, lyrics) are the better lever.

## 8. Two modes, and why numbers must say which one

| Scenario | Audio only | With the artist's history |
| --- | --- | --- |
| Songs by artists **already rated** | 78.2% | **94.3%** |
| Songs by **new** artists | 76.8% | 76.2% (no change) |
| All songs in a random split (about 45% are seen artists) | 77.5% | 84.3% |

(Mean of three random 80/20 splits.) If you add the artist's past like-rate (a cross-fitted target encoding), it helps for known artists and does nothing for new ones. Offer it as a separate mode (`python train_model.py --with-artist`) and always state which number you are quoting. A headline of "84%" would be true for a random split and misleading for "recommend me new music".

## 9. How to describe this honestly (resume and interviews)

Fill-in suggestions for the placeholders in your resume, using results **you have reproduced by running the notebook**:

- *Cleaned and explored Kaggle's Spotify Song Attributes dataset in Python (JupyterLab), **[preprocessing steps]***: "log-transforming skewed features, scaling, and removing repeated songs".
- *Trained and validated **[model]** with **[validation method]**, reaching **[metric]** on held-out data*: "Trained and validated an SVM, random forest and boosting ensemble with artist-grouped cross-validation: 77.5% accuracy, 0.86 ROC AUC on unseen artists".
- A stronger third bullet if there is room: "Showed that random cross-validation overstated an artist-aware model by 16 points; chose artist-grouped validation".

What to avoid: quoting the 84% random-split number as the headline; saying the ensemble "beat" the SVM or forest on the test set (it did not, within error); saying more tuning improved results.

## 10. Concepts, in plain language

- **Data leakage.** Any way the validation data influences training. Examples here: the same artist on both sides of a split; fitting a scaler on all rows before splitting; keeping the CSV's unnamed index column, which predicts the label perfectly because the file is sorted with every liked song first. Fix: group the folds, fit every preprocessing step inside the pipeline, and let `check_features` and `assert_no_overlap` refuse leaky inputs.
- **Permutation test.** Score the same model on shuffled labels many times. Shuffled scores should sit at chance (0.5 ROC AUC); here they average 0.499 against 0.845 on the real labels (random forest, 100 shuffles, artist-grouped folds), so the folds and features carry no hidden route to the label.
- **Grouped cross-validation.** Folds that keep all rows of a group (an artist) together, so validation measures performance on new groups.
- **Paired comparison and standard error.** Every variant is scored on identical folds, so only the difference matters; a difference smaller than about 2 standard errors is noise. The correction accounts for folds sharing training rows.
- **Nested cross-validation.** Tuning and scoring on the same folds is optimistic. Nested CV tunes inside each training fold and scores on folds the tuner never saw.
- **ROC AUC.** The chance that a randomly chosen liked song gets a higher score than a randomly chosen disliked one. 0.5 is guessing; 1.0 is perfect ranking. It does not depend on the 0.5 cut-off.
- **Precision at top k.** Of the k songs ranked highest, what fraction were truly liked; the practical recommender metric.
- **Calibration.** Whether "70%" really means 70% of such songs are liked. Ranking is unaffected by calibration.
- **Skew and log transform.** Heavy right tails make distances dominated by a few large values. A log transform compresses the tail.
- **Scale sensitivity.** SVMs and kNN use distances; trees use thresholds. So scaling matters for the first two and not for the third.
- **Target encoding.** Replacing a category (artist) by the average label seen for it, computed on other folds so a row never sees its own label.
- **Soft voting.** Averaging the predicted probabilities of different models; it helps when their errors differ.
- **Learning curve.** Performance versus training size; shows whether more data would help.

## 11. Repository housekeeping found while reading the repo

- The ignore file is named `gitignore` (no leading dot), so git is not using it. Rename it to `.gitignore` (an updated one is included).
- `data.csv` is committed to the repo root even though the README says the CSV is not included and the script reads `data/spotify.csv`. Remove it from the repo (`git rm --cached data.csv`) and keep a local copy at `data/spotify.csv`. It will remain in the commit history; check the dataset's terms on Kaggle if that matters to you.
- As committed, `spotify_extension.py` fails for anyone who clones the repo, because `data/spotify.csv` does not exist. The new `spotify_model.data.find_data` accepts either location.
- Eight `cpsc330hw*` repos are public; check your course's policy on publishing homework solutions.

## 12. Limitations

One listener's taste; 2,017 songs; one dataset. A test-set interval of about ±4.7 points means differences below that are not evidence. The model predicts this person's likes, not songs in general. Spotify audio features exclude genre, era and lyrics, which likely explain a good part of the remaining error.
