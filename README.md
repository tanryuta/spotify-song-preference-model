# Spotify Song Preference Model

Predicting whether a listener liked a song from its Spotify audio features, and
comparing several models fairly with cross-validation.

## Data
Kaggle's [Spotify Song Attributes](https://www.kaggle.com/geomack/spotifyclassification)
dataset (~2,000 songs, binary `target` = liked or not). Download it and save it as
`data/spotify.csv` (the CSV is not included in this repo).

## Approach
- 80/20 train/test split (`random_state=123`); text columns (song title, artist) dropped
- 10-fold cross-validation on the training set for four models: majority-class
  baseline, decision tree (depth 5), logistic regression, and a tuned random forest
- Best model chosen by CV score, then evaluated once on the test set
- Interpretation with permutation importance and logistic regression coefficients

## Results
<!-- Fill in from your own run, e.g.: -->
| Model | CV accuracy |
|---|---|
| Baseline | _ |
| Decision tree | _ |
| Logistic regression | _ |
| Random forest (tuned) | _ |

Test accuracy of the selected model: _  (baseline: _)

![Model comparison](figures/model_comparison.png)
![Feature importance](figures/feature_importance.png)

**Key findings:** _2-3 sentences in your own words._

**Limitations:** one listener's preferences, ~2,000 songs; results may not
generalize to other people.

## Run it
```bash
pip install -r requirements.txt
python spotify_extension.py
```
Charts are saved to `figures/`.

## Tech
Python, pandas, scikit-learn, matplotlib
