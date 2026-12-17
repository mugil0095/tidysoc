import numpy as np

from triagecrew.drift import MIN_N, profile, psi, report

COLS = ["n_alerts", "duration_min", "cat_Malware"]


def _data(rng, n, shift=0.0, preds=("TruePositive", "BenignPositive", "FalsePositive"), p=(0.4, 0.4, 0.2)):
    X = np.column_stack([rng.poisson(3, n) + shift * 10, rng.exponential(30, n), rng.binomial(1, 0.1, n)])
    return X.astype(float), rng.choice(preds, n, p=p)


def test_psi_is_zero_for_the_same_shares_and_grows_with_the_shift():
    p = np.array([0.25, 0.25, 0.5])
    assert psi(p, p) == 0
    assert 0 < psi(p, np.array([0.3, 0.3, 0.4])) < psi(p, np.array([0.6, 0.3, 0.1]))


def test_same_distribution_is_ok_and_a_shifted_feature_is_flagged():
    rng = np.random.default_rng(0)
    ref = profile(*_data(rng, 20_000), COLS)
    same = report(ref, *_data(rng, 2_000))
    assert same["level"] == "ok" and all(f["psi"] < 0.1 for f in same["features"])
    shifted = report(ref, *_data(rng, 2_000, shift=1.0))
    assert shifted["level"] == "drift" and shifted["features"][0]["feature"] == "n_alerts"
    assert shifted["features"][0]["psi"] > 0.25 and shifted["features"][0]["level"] == "drift"


def test_a_change_in_the_predicted_mix_is_flagged():
    rng = np.random.default_rng(1)
    ref = profile(*_data(rng, 20_000), COLS)
    out = report(ref, *_data(rng, 2_000, p=(0.05, 0.15, 0.8)))
    assert out["pred_psi"] > 0.25 and out["level"] == "drift"
    assert abs(sum(out["pred_mix"].values()) - 1) < 1e-9


def test_too_few_incidents_give_no_verdict():
    rng = np.random.default_rng(2)
    ref = profile(*_data(rng, 5_000), COLS)
    few = report(ref, *_data(rng, MIN_N - 1))
    assert few["level"] == "too_few"
    assert {f["level"] for f in few["features"]} == {"too_few"}  # live: 2 incidents had rows marked "drift"
    assert report(ref, np.zeros((0, 3)), np.array([]))["level"] == "too_few"
