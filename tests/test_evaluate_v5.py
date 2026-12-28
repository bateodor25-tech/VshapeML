"""Pin the published V5 metrics and the audit figures quoted in the README."""
import json

import numpy as np
import pytest

import evaluate_v5 as ev

pytestmark = pytest.mark.filterwarnings("ignore:X does not have valid feature names")
AUDIT = json.loads((ev.ROOT / "results" / "v5_audit.json").read_text())


@pytest.fixture(scope="module")
def data():
    train, test, dataset = (ev.load_split(n) for n in ("train", "test", "dataset"))
    return train, test, dataset, ev.published_probabilities(test)


def test_published_metrics_reproduce(data):
    _, test, _, proba = data
    default = ev.score(test["label"], proba, 0.5)
    tuned = ev.score(test["label"], proba, 0.62)
    assert default["n"] == 151
    assert default["auc"] == pytest.approx(0.8040, abs=1e-3)
    assert default["accuracy"] == pytest.approx(0.7417, abs=1e-3)
    assert default["majority_accuracy"] == pytest.approx(0.6887, abs=1e-3)
    assert tuned["accuracy"] == pytest.approx(0.7947, abs=1e-3)
    assert tuned["f1"] == pytest.approx(0.6593, abs=1e-3)


def test_metadata_matches_model(data):
    meta = ev.load_meta()
    assert meta["auc"] == pytest.approx(AUDIT["headline"]["threshold_0.50"]["auc"], abs=1e-3)
    assert len(meta["feature_cols"]) == 18


def test_per_event_results(data):
    _, test, _, proba = data
    for event, expected in AUDIT["per_event"].items():
        mask = (test["event_name"] == event).to_numpy()
        got = ev.score(test["label"][mask], proba[mask])
        assert got["n"] == expected["n"]
        assert got["auc"] == pytest.approx(expected["auc"], abs=1e-3)
        assert got["accuracy"] == pytest.approx(expected["accuracy"], abs=1e-3)


def test_vix_baseline(data):
    _, test, _, _ = data
    assert ev.roc_auc_score(test["label"], test["VIX"]) == pytest.approx(0.760, abs=1e-3)


def test_documented_data_issues(data):
    train, test, _, _ = data
    tail = test[ev.unresolved(test)]
    assert len(tail) == 8
    assert set(tail["event_name"]) == {"Liberation Day Tariffs"}
    assert tail["label"].sum() == 0
    assert train.index.duplicated().sum() == 26
    assert (test.loc[test["event_name"] == "Fed Rate Hikes 2022", "Dollar_Change"] == 0).all()
    # Monthly mean stamped on day 1: the week before the 15 March 2020 cut already
    # shows the March average of 0.65.
    assert test.loc["2020-03-06", "Fed_Rate"] == pytest.approx(0.65)


def test_refit_matches_published_model(data):
    train, test, _, proba = data
    refit = ev.fit_predict(train, test, ev.load_meta()["feature_cols"]).mean(axis=1)
    np.testing.assert_allclose(refit, proba, atol=0.01)


def test_expanding_window_is_near_chance(data):
    _, _, dataset, _ = data
    rows = ev.expanding_window(dataset, ev.load_meta()["feature_cols"])
    mean_auc = np.mean([r["auc"] for r in rows])
    mean_vix = np.mean([r["vix_auc"] for r in rows])
    assert mean_auc == pytest.approx(AUDIT["expanding_window"]["mean_auc"], abs=0.02)
    assert mean_vix == pytest.approx(AUDIT["expanding_window"]["mean_vix_auc"], abs=1e-3)
    assert mean_vix > mean_auc


def test_other_versions_reproduce():
    for name, row in ev.other_versions().items():
        assert row["auc"] == pytest.approx(row["auc_published"], abs=1e-3), name
        assert row["vix_auc"] == pytest.approx(AUDIT["other_versions"][name]["vix_auc"], abs=1e-3)


def test_block_bootstrap_keeps_events_and_length():
    y = np.array([0, 1] * 10)
    events = np.array(["a"] * 12 + ["b"] * 8)

    def counts(sample):
        return [(sample < 12).sum(), (sample >= 12).sum()]

    draws = ev.block_bootstrap(y, events, counts, block=5, n_boot=20)
    assert (draws == [12, 8]).all()


def test_shift_test_detects_signal_and_noise():
    y = np.repeat([0, 1, 0], 10)
    events = np.array(["a"] * 30)
    assert ev.shift_test(y, y.astype(float), events, 500) < 0.1
    assert ev.shift_test(y, np.zeros(30), events, 500) == 1.0
