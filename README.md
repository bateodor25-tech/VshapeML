# VshapeML: V-shape recovery classification for the S&P 500

[![CI](https://github.com/bateodor25-tech/VshapeML/actions/workflows/ci.yml/badge.svg)](https://github.com/bateodor25-tech/VshapeML/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A machine learning study that asks, for each week inside a market crisis, whether
the S&P 500 will be more than 5% higher 60 trading days later (**V-shape**) or not
(**Non-V**). It uses technical and macroeconomic features and ten crisis windows
between 2000 and 2025.

The project went through five versions (V1 to V5), plus a Nasdaq variant and a set
of validation notebooks. The repository also contains an audit of its own results:
the published numbers reproduce, but several of the conclusions first drawn from
them do not hold up. Both are documented below.

*Research and learning project. Not investment advice.*

## Summary of findings

- The V5 voting ensemble scores **AUC 0.804** and **accuracy 0.742** on its test set
  (151 weeks). Always predicting Non-V gives accuracy 0.689.
- **The raw VIX level alone scores AUC 0.760 on the same weeks.** The 0.044 gap is not
  distinguishable from zero (95% block-bootstrap interval -0.034 to +0.136).
- Trained on past crises and tested on the next one, the ensemble averages
  **AUC 0.518 over 7 rounds**, close to chance. VIX averages 0.795 on the same events.
- As a timing signal it did not beat simple investing: in the continuous 2020-2026
  backtest it returned +36% against +113% for buy-and-hold.

The useful result is therefore a negative one: with ten crises, the model does not
show an edge over a single volatility reading.

## Results

Saved outputs of `V5/v5_modeling.ipynb`, reproduced by `scripts/evaluate_v5.py`:

| Model (V5, 18 features) | AUC | Accuracy |
|---|---|---|
| **Voting ensemble (NB + LightGBM + RF)** | **0.804** | **0.742** |
| Naive Bayes | 0.778 | 0.735 |
| LightGBM | 0.754 | 0.748 |
| Random Forest | 0.675 | 0.669 |
| Logistic Regression | 0.664 | 0.543 |
| SVM RBF | 0.523 | 0.490 |
| *Baseline: raw VIX level* | *0.760* | - |
| *Baseline: always Non-V* | *0.500* | *0.689* |

Accuracy uses a 0.5 threshold. The tuned 0.62 threshold gives 0.795, but it was
selected on this same test set.

### Per test event

| Event | Weeks | V-shape weeks | Ensemble AUC | VIX AUC | Ensemble accuracy | Majority class |
|---|---|---|---|---|---|---|
| Dotcom (last 40 weeks) | 40 | 5 | 0.937 | 0.937 | 0.850 | 0.875 |
| COVID Crash | 33 | 22 | 0.880 | 0.884 | 0.788 | 0.667 |
| Fed Rate Hikes 2022 | 52 | 7 | 0.654 | 0.810 | 0.692 | 0.865 |
| Liberation Day 2025 | 26 | 13 | 0.840 | 0.893 | 0.615 | 0.500 |

### Versions

| Version | Frequency | Task | Best model | Published metric | Reference on the same test set |
|---|---|---|---|---|---|
| V1 | Daily | 3 classes, one label per event | KNN | Accuracy 0.522 | Majority class 0.386 |
| V2 | Daily | 3 classes, dynamic labels | KNN | Accuracy 0.495 | Not reproducible (no notebook or data) |
| V3 | Daily | Binary | Naive Bayes | AUC 0.705 | VIX AUC 0.766 |
| V4 | Weekly | Binary | LightGBM | AUC 0.764 | VIX AUC 0.760 |
| V5 | Weekly | Binary + FRED macro | Voting ensemble | AUC 0.804 | VIX AUC 0.760 |
| Nasdaq | Weekly | Binary, +8% | SVM RBF | AUC 0.678 | VIX AUC 0.770 |

### Expanding window

| Test event | Earlier events in training | Ensemble AUC (published) | Ensemble AUC (V5 data) | VIX AUC |
|---|---|---|---|---|
| Flash Crash | 3 | 0.256 | 0.359 | 0.436 |
| European Debt Crisis | 4 | 0.453 | 0.408 | 0.835 |
| Taper Tantrum | 5 | 0.131 | 0.376 | 0.742 |
| China Devaluation | 6 | 0.503 | 0.244 | 0.964 |
| COVID Crash | 7 | 0.831 | 0.826 | 0.884 |
| Fed Rate Hikes 2022 | 8 | 0.603 | 0.594 | 0.810 |
| Liberation Day 2025 | 9 | 0.852 | 0.811 | 0.893 |
| **Mean** | | **0.518** | **0.517** | **0.795** |

"Published" is `Paper/data/expanding_window_v5_results.csv`. "V5 data" repeats the
procedure on `V5/v5_dataset.csv`, because the notebook builds two features
differently from V5 (see the note inside it).

### Economic tests

All outputs come from notebooks in `Paper/`.

| Test | Period | With V5 signal | Benchmark |
|---|---|---|---|
| Market timing (`archive/..._v2`) | 2020-2026 | +36.3% | +112.5% buy-and-hold |
| Accelerated DCA (`archive/..._v3`) | 2017-2026 | $89,885 | $91,077 plain DCA |
| DCA with pause (`economic_significance_v6`) | 2017-2026 | $90,738 | $91,077 plain DCA |
| Accelerated DCA, QQQ (`archive/..._v4`) | 2017-2026 | $117,064 | $120,417 plain DCA |
| Accelerated DCA, IWM | 2017-2026 | $77,537 | $77,271 plain DCA |
| Accelerated DCA, SOXX | 2017-2026 | $196,841 | $203,524 plain DCA |
| Lump sum on signal (`archive/..._v5`) | 4 corrections | Same entry in 3, 7.0 points worse after 12 months in 1 | Buy at the drawdown trigger |
| Timing inside the test windows (`archive/economic_significance`) | 151 weeks | +49.3% | -29.1% buy-and-hold |

The last row is the only clear win. It uses the threshold tuned on those same weeks
and assumes the start and end of each crisis are known. An earlier version of that
notebook reported +678% against +210%; those figures were wrong because the price jump between
two separate crises was counted as a weekly return.

## Known methodological limitations

Figures come from `results/v5_audit.json`, written by `scripts/evaluate_v5.py`.

**Selection on the test set.** The three ensemble members are the top three by test
AUC, and the 0.62 threshold maximises F1 on the test set. With both choices made by
leave-one-crisis-out validation on the training events, the procedure picks other
members (Naive Bayes, Logistic Regression, SVM) and a threshold of 0.13. That gives
test AUC 0.722 and accuracy 0.397. The published trio has a cross-validated training
AUC of 0.558. All five versions were also compared on the same test events.

**Overlapping labels.** Each weekly label looks 60 trading days (about 12 weeks)
ahead, so neighbouring rows share most of their outcome. The 151 test weeks hold
about 13 non-overlapping windows from 4 episodes. The AUC interval widens from
[0.726, 0.877] with an ordinary bootstrap to [0.702, 0.905] with 12-week blocks. The
DeLong, McNemar and permutation tests in `Paper/statistical_tests.ipynb` assume
independent observations, so their p < 0.001 should not be taken at face value. Two
checks that respect the overlap still find some signal: the gain over the 4-week
momentum benchmark (+0.264, interval +0.078 to +0.474), and a test that rotates labels in
time within each event (p < 0.001). Neither corrects for selection on the test set.

**Accuracy against the majority class.** The gain of 5.3 points over always
predicting Non-V has a block-bootstrap interval of -7.3 to +16.6 points.

**Train and test are not fully separate.** The test set has four segments, not three
unseen crises: 40 of its 151 weeks are the end of the Dotcom crash, whose beginning
is in the training set. The labels of the last 12 Dotcom training weeks depend on
prices from the test period. The 9/11 window lies inside the Dotcom window, so 26
training weeks appear twice and there are nine distinct episodes, not ten.

**Unknown labels stored as Non-V.** Prices end on 2025-08-29, so the last 8 Liberation
Day weeks have no 60-day outcome. A missing return compared with 5% evaluates to
`False`, so they are labelled 0. V3, V4 and Nasdaq have the same problem. Without
those weeks the published model scores AUC 0.791. Refitted without the duplicated and
overlapping training weeks as well, it scores 0.741, level with VIX (0.742).

**Macro features.** `Dollar_Change` is exactly 0 for every 2022 and 2025 test week,
because the FRED series `DTWEXM` was discontinued and forward-filled. `Fed_Rate` ranks
first in both tree models, narrowly ahead of VIX in the Random Forest (0.159 against
0.156). However, 63% of its variance is between events, so it can act as an identifier
of the episode, and importance scores do not show that monetary policy drives recoveries.
`FEDFUNDS` is also a monthly average stamped on the first of the month: the row for
2020-03-06 already contains the average that includes the cut of 15 March. Series are
current FRED vintages, not first releases.

**Event windows are chosen with hindsight.** Start and end dates were set by hand after
the fact, and `Phase` counts weeks from that start. In real time neither is known. The
price-based features (`Dist_Local_Min`, moving averages, RSI, slopes) use trailing
windows only and do not look ahead.

**Too few crises.** An earlier version of this README claimed that the model needs at
least 7 crises to be reliable. That rests on seven expanding-window rounds (correlation
0.795 between training size and AUC; 0.728 on the V5 data), of which only two exceed
AUC 0.7. In rounds 2 to 4 the ensemble is at or below chance while VIX alone scores 0.74
to 0.96, so the events themselves were not unpredictable.

## Repository layout

```
├── V1/                       Daily, 3 classes: analysis, modelling, dataset
├── V2/                       Daily, dynamic labels: model and plots only
├── V3/                       Daily, binary
├── V4/                       Weekly, binary, first dashboard
├── V5/
│   ├── v5_data.ipynb         Download, features, labels, split
│   ├── v5_modeling.ipynb     Training and evaluation
│   ├── dashboard_v5.ipynb    Weekly signal from live data
│   ├── v5_*.csv / *.json     Dataset, split, feature list
│   └── models/               v5_ensemble.pkl, v5_scaler.pkl, v5_model_meta.json
├── Nasdaq/                   Same approach on ^IXIC
├── Paper/
│   ├── benchmarks.ipynb, statistical_tests.ipynb
│   ├── sensitivity_analysis.ipynb, expanding_window.ipynb
│   ├── economic_significance_v6.ipynb
│   ├── archive/              Earlier economic tests (first version to v5)
│   └── data/, plots/         Results and figures
├── scripts/evaluate_v5.py    Offline reproduction and audit of V5
├── results/v5_audit.json     Output of that script
└── tests/                    Metric and notebook checks
```

Notebook text and comments are in Romanian.

## Setup

Python 3.11 to 3.13 (tested). The pickled models need scikit-learn 1.7.2, which is
pinned in `requirements.txt`. Only load pickle files from sources you trust.

```bash
git clone https://github.com/bateodor25-tech/VshapeML.git
cd VshapeML
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

python scripts/evaluate_v5.py    # about 30 seconds, no network needed
pytest
```

The modelling notebooks, `benchmarks`, `statistical_tests` and
`archive/economic_significance` run from the committed data. The data notebooks, the
dashboards and the remaining `Paper/` notebooks download from Yahoo Finance and, in most
cases, FRED. Start Jupyter from the notebook's own folder. FRED needs a
[free API key](https://fred.stlouisfed.org/docs/api/api_key.html):

```bash
export FRED_API_KEY=your_key     # PowerShell: $env:FRED_API_KEY = "your_key"
```

## Method

- **Label:** 1 if the S&P 500 return over the next 60 trading days exceeds 5%, taken as
  the most frequent daily value in the week.
- **Technical features (12):** Return_1w, Return_4w, Dist_MA50, Dist_MA200,
  Dist_Local_Min, VIX, VIX_Ratio, VIX_Trend_20d, Volume_Ratio, RSI, SP500_Trend_20d,
  Phase.
- **Macro features (6):** Yield_Curve, Yield_Curve_Change, Jobless_Ratio, Credit_Spread,
  Dollar_Change, Fed_Rate.
- **Training:** 342 weeks (88 V-shape). `StandardScaler` is fitted on the training set
  only. The ensemble averages the predicted probabilities.
- **Sensitivity:** return thresholds of 3/5/7% and horizons of 45/60/90 days, technical
  features only: AUC 0.685 to 0.777, standard deviation 0.034.

| Data | Source | Series |
|---|---|---|
| S&P 500, Nasdaq, VIX | Yahoo Finance | ^GSPC, ^IXIC, ^VIX |
| Yield curve | FRED | T10Y2Y |
| Jobless claims | FRED | ICSA |
| High-yield credit spread | FRED | BAMLH0A0HYM2 |
| Dollar index (discontinued) | FRED | DTWEXM |
| Fed funds rate | FRED | FEDFUNDS |

## Possible next steps

1. Rebuild the labels with prices up to at least November 2025 and drop unresolved weeks.
2. Use a rule that can be applied in real time (for example a 7% drawdown trigger)
   instead of hand-picked windows. This also adds many more episodes.
3. Select models only inside training folds, with a gap of 60 trading days, and use VIX
   as the baseline to beat.
4. Use first-release macro data (ALFRED) and a dollar index that is still published.

## Author

**Baciu Teodor Bogdan**, 2026. Built as an independent research project alongside a
machine learning course.

## License

[MIT](LICENSE)
