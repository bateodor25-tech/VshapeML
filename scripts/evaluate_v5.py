"""Reproduce and stress-test the V5 results from the data committed in this repo.

Runs offline: it only reads V5/*.csv and V5/models/*. It prints a summary and
writes results/v5_audit.json, which is where the figures in the README come from.

    python scripts/evaluate_v5.py
"""
from __future__ import annotations

import argparse
import json
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
V5 = ROOT / "V5"

# Prices in v5_data.ipynb stop on 2025-08-29. From the week ending 2025-06-13 on,
# no trading day has a 60-day forward return, so the 0 label means "unknown".
FIRST_UNRESOLVED_WEEK = pd.Timestamp("2025-06-13")
LABEL_WEEKS = 12  # a 60-trading-day label spans about 12 weekly rows
PUBLISHED_MEMBERS = ("Naive Bayes", "LightGBM", "Random Forest")
CHRONOLOGICAL_EVENTS = (
    "Dotcom Crash", "9/11", "Global Financial Crisis", "Flash Crash",
    "European Debt Crisis", "Taper Tantrum", "China Devaluation",
    "COVID Crash", "Fed Rate Hikes 2022", "Liberation Day Tariffs",
)
THRESHOLD_GRID = np.arange(0.10, 0.91, 0.01)


# --------------------------------------------------------------------- loading
def load_split(name: str) -> pd.DataFrame:
    return pd.read_csv(V5 / f"v5_{name}.csv", index_col=0, parse_dates=True)


def load_meta() -> dict:
    return json.loads((V5 / "models" / "v5_model_meta.json").read_text())


def published_probabilities(df: pd.DataFrame) -> np.ndarray:
    """P(V-shape) from the committed scaler and voting ensemble."""
    with open(V5 / "models" / "v5_scaler.pkl", "rb") as fh:
        scaler = pickle.load(fh)
    with open(V5 / "models" / "v5_ensemble.pkl", "rb") as fh:
        ensemble = pickle.load(fh)
    x = df[load_meta()["feature_cols"]].to_numpy()
    return ensemble.predict_proba(scaler.transform(x))[:, 1]


def unresolved(df: pd.DataFrame) -> np.ndarray:
    return np.asarray(df.index >= FIRST_UNRESOLVED_WEEK)


# --------------------------------------------------------------------- metrics
def majority_accuracy(y) -> float:
    rate = float(np.mean(y))
    return max(rate, 1 - rate)


def score(y, proba, threshold: float = 0.5) -> dict:
    pred = np.asarray(proba) >= threshold
    return {
        "n": int(len(y)),
        "auc": roc_auc_score(y, proba),
        "accuracy": accuracy_score(y, pred),
        "majority_accuracy": majority_accuracy(y),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "f1": f1_score(y, pred, zero_division=0),
    }


def block_bootstrap(y, events, stat, block: int, n_boot: int, seed: int = 0) -> np.ndarray:
    """Circular block bootstrap inside each event. block=1 is the usual iid one."""
    y, events = np.asarray(y), np.asarray(events)
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(events == e) for e in pd.unique(events)]
    draws = []
    while len(draws) < n_boot:
        sample = []
        for idx in groups:
            starts = rng.integers(0, len(idx), int(np.ceil(len(idx) / block)))
            picks = (starts[:, None] + np.arange(block)) % len(idx)
            sample.append(idx[picks.ravel()[: len(idx)]])
        sample = np.concatenate(sample)
        if y[sample].min() != y[sample].max():
            draws.append(stat(sample))
    return np.array(draws)


def shift_test(y, proba, events, n_perm: int, seed: int = 0) -> float:
    """One-sided p-value when labels are rotated in time inside each event.

    Rotation keeps the autocorrelation of the labels, which an ordinary
    permutation destroys.
    """
    y, events = np.asarray(y), np.asarray(events)
    rng = np.random.default_rng(seed)
    observed = roc_auc_score(y, proba)
    groups = [np.flatnonzero(events == e) for e in pd.unique(events)]
    hits = 0
    for _ in range(n_perm):
        rotated = y.copy()
        for idx in groups:
            rotated[idx] = np.roll(y[idx], rng.integers(0, len(idx)))
        hits += roc_auc_score(rotated, proba) >= observed
    return (hits + 1) / (n_perm + 1)


def interval(values) -> list[float]:
    return np.percentile(values, [2.5, 97.5]).tolist()


# ------------------------------------------------------------------ refitting
def base_models() -> dict:
    """Same estimators and hyper-parameters as V5/v5_modeling.ipynb."""
    return {
        "Naive Bayes": GaussianNB(),
        "Logistic Regression": LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=42),
        "SVM RBF": SVC(
            kernel="rbf", class_weight="balanced", probability=True, random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=5, class_weight="balanced", random_state=42),
        "LightGBM": LGBMClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.05,
            is_unbalance=True, random_state=42, verbose=-1),
    }


def fit_predict(train, test, features, members=PUBLISHED_MEMBERS) -> pd.DataFrame:
    """Fit each member on `train` and return one probability column per member."""
    scaler = StandardScaler().fit(train[features].to_numpy())
    x_train = scaler.transform(train[features].to_numpy())
    x_test = scaler.transform(test[features].to_numpy())
    models = base_models()
    return pd.DataFrame({
        name: models[name].fit(x_train, train["label"]).predict_proba(x_test)[:, 1]
        for name in members
    }, index=test.index)


def best_f1_threshold(y, proba) -> float:
    scores = [f1_score(y, proba >= t, zero_division=0) for t in THRESHOLD_GRID]
    return float(THRESHOLD_GRID[int(np.argmax(scores))])


def select_on_train(train, test, features) -> dict:
    """Pick members and threshold with leave-one-crisis-out CV on train only."""
    # 9/11 sits inside the Dotcom window, so both go in the same fold.
    folds = train["event_name"].replace({"9/11": "Dotcom Crash"}).to_numpy()
    names = tuple(base_models())
    oof = pd.DataFrame(0.0, index=range(len(train)), columns=list(names))
    for fold in pd.unique(folds):
        held = folds == fold
        oof.loc[held] = fit_predict(train[~held], train[held], features, names).to_numpy()
    y = train["label"].to_numpy()
    cv_auc = {name: roc_auc_score(y, oof[name]) for name in names}
    top3 = sorted(names, key=cv_auc.get, reverse=True)[:3]
    threshold = best_f1_threshold(y, oof[top3].mean(axis=1).to_numpy())
    proba = fit_predict(train, test, features, top3).mean(axis=1)
    return {
        "cv_auc": cv_auc,
        "cv_auc_published_members": roc_auc_score(y, oof[list(PUBLISHED_MEMBERS)].mean(axis=1)),
        "members": top3,
        "threshold": threshold,
        "test": score(test["label"], proba, threshold),
    }


def expanding_window(dataset, features, min_train: int = 3) -> list[dict]:
    """Train on all earlier crises, test on the next one."""
    rows = []
    for i in range(min_train, len(CHRONOLOGICAL_EVENTS)):
        train = dataset[dataset["event_name"].isin(CHRONOLOGICAL_EVENTS[:i])]
        test = dataset[dataset["event_name"] == CHRONOLOGICAL_EVENTS[i]]
        proba = fit_predict(train, test, features).mean(axis=1)
        rows.append({
            "event": CHRONOLOGICAL_EVENTS[i],
            "train_events": i,
            **score(test["label"], proba),
            "vix_auc": roc_auc_score(test["label"], test["VIX"]),
        })
    return rows


def other_versions() -> dict:
    """Committed best model of V3, V4 and Nasdaq against the raw VIX level."""
    specs = {
        "V3": ("V3/models/v3_{}", "V3/v3_test.csv"),
        "V4": ("V4/models/v4_{}", "V4/v4_test.csv"),
        "Nasdaq": ("Nasdaq/models/nasdaq_{}", "Nasdaq/nasdaq_test.csv"),
    }
    out = {}
    for name, (pattern, csv) in specs.items():
        test = pd.read_csv(ROOT / csv, index_col=0, parse_dates=True)
        meta = json.loads((ROOT / pattern.format("model_meta.json")).read_text())
        with open(ROOT / pattern.format("scaler.pkl"), "rb") as fh:
            scaler = pickle.load(fh)
        with open(ROOT / pattern.format("best_model.pkl"), "rb") as fh:
            model = pickle.load(fh)
        proba = model.predict_proba(scaler.transform(test[meta["feature_cols"]]))[:, 1]
        out[name] = {
            "model": meta["model_name"],
            "auc_published": meta["auc"],
            "auc": roc_auc_score(test["label"], proba),
            "accuracy_published": meta["accuracy"],
            "majority_accuracy": majority_accuracy(test["label"]),
            "vix_auc": roc_auc_score(test["label"], test["VIX"]),
        }
    return out


# --------------------------------------------------------------------- report
def run(n_boot: int = 4000, n_perm: int = 10000) -> dict:
    train, test, dataset = (load_split(n) for n in ("train", "test", "dataset"))
    meta = load_meta()
    features = meta["feature_cols"]
    y, events = test["label"].to_numpy(), test["event_name"].to_numpy()
    vix = test["VIX"].to_numpy()
    momentum = test["Return_4w"].to_numpy()
    proba = published_probabilities(test)
    known = ~unresolved(test)
    dates = train.index
    overlap = (train["event_name"] == "Dotcom Crash").to_numpy() & np.asarray(
        dates > test.index.min() - pd.Timedelta(weeks=LABEL_WEEKS + 1))

    def auc_gap(other):
        return lambda s: roc_auc_score(y[s], proba[s]) - roc_auc_score(y[s], other[s])

    def boot(stat, block):
        return block_bootstrap(y, events, stat, block, n_boot)

    out = {
        "headline": {
            "threshold_0.50": score(y, proba, 0.5),
            "threshold_0.62": score(y, proba, meta["optimal_threshold"]),
        },
        "per_event": {
            e: {**score(y[events == e], proba[events == e]),
                "vix_auc": roc_auc_score(y[events == e], vix[events == e])}
            for e in pd.unique(events)
        },
        "single_feature_auc": {
            "VIX": roc_auc_score(y, vix),
            "VIX_Ratio": roc_auc_score(y, test["VIX_Ratio"]),
            "Return_4w": roc_auc_score(y, momentum),
            "VIX_on_train": roc_auc_score(train["label"], train["VIX"]),
        },
        "uncertainty": {
            "auc_ci_iid": interval(boot(lambda s: roc_auc_score(y[s], proba[s]), 1)),
            "auc_ci_block": interval(boot(lambda s: roc_auc_score(y[s], proba[s]), LABEL_WEEKS)),
            "auc_minus_momentum_ci_block": interval(boot(auc_gap(momentum), LABEL_WEEKS)),
            "auc_minus_vix": roc_auc_score(y, proba) - roc_auc_score(y, vix),
            "auc_minus_vix_ci_block": interval(boot(auc_gap(vix), LABEL_WEEKS)),
            "accuracy_minus_majority_ci_block": interval(boot(
                lambda s: accuracy_score(y[s], proba[s] >= 0.5) - majority_accuracy(y[s]),
                LABEL_WEEKS)),
            "shift_test_p": shift_test(y, proba, events, n_perm),
        },
        "data_issues": {
            "unresolved_test_labels": int((~known).sum()),
            "duplicated_train_weeks": int(dates.duplicated().sum()),
            "train_weeks_overlapping_test_labels": int(overlap.sum()),
            "dotcom_weeks_in_test": int((events == "Dotcom Crash").sum()),
            "test_dollar_change_zero_share": {
                e: float((test.loc[events == e, "Dollar_Change"] == 0).mean())
                for e in pd.unique(events)},
            "fed_rate_variance_between_events": float(
                1 - (dataset["Fed_Rate"] - dataset.groupby("event_name")["Fed_Rate"]
                     .transform("mean")).pow(2).sum()
                / (dataset["Fed_Rate"] - dataset["Fed_Rate"].mean()).pow(2).sum()),
        },
        "published_model_known_labels_only": {
            **score(y[known], proba[known]), "vix_auc": roc_auc_score(y[known], vix[known])},
    }

    def refit(tr, te, cols=features):
        return score(te["label"], fit_predict(tr, te, cols).mean(axis=1))

    dedup = ~dates.duplicated()
    out["refit"] = {
        "as_published": refit(train, test),
        "clean_train_and_known_labels": refit(train[dedup & ~overlap], test[known]),
        "without_Fed_Rate": refit(train, test, [c for c in features if c != "Fed_Rate"]),
        "without_Dollar_Change": refit(train, test, [c for c in features if c != "Dollar_Change"]),
        "without_macro": refit(train, test, [c for c in features if c not in meta["macro_features"]]),
    }
    out["selection_on_train_only"] = select_on_train(train, test, features)
    rows = expanding_window(dataset, features)
    aucs = [r["auc"] for r in rows]
    out["expanding_window"] = {
        "rounds": rows,
        "mean_auc": float(np.mean(aucs)),
        "mean_vix_auc": float(np.mean([r["vix_auc"] for r in rows])),
        "corr_train_events_auc": float(np.corrcoef([r["train_events"] for r in rows], aucs)[0, 1]),
    }
    out["other_versions"] = other_versions()
    return out


def rounded(obj, digits: int = 4):
    if isinstance(obj, dict):
        return {k: rounded(v, digits) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [rounded(v, digits) for v in obj]
    return round(float(obj), digits) if isinstance(obj, (float, np.floating)) else obj


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n-boot", type=int, default=4000)
    parser.add_argument("--n-perm", type=int, default=10000)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "v5_audit.json")
    args = parser.parse_args()
    warnings.filterwarnings("ignore", message="X does not have valid feature names")
    result = rounded(run(args.n_boot, args.n_perm))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
