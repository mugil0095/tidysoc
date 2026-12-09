import polars as pl
import pytest

from triagecrew.data.columns import BP, FP, TP
from triagecrew.features.encoding import apply_target_encoder, fit_target_encoder, oof_target_encode

COLS = ["te_OrgId_TP", "te_OrgId_BP", "te_OrgId_FP"]


def _frame():
    labels = [TP] * 30 + [BP] * 50 + [FP] * 20
    orgs = ["A"] * 50 + ["B"] * 49 + ["solo"]
    return pl.DataFrame({"OrgId": orgs, "label": labels})


def test_oof_never_uses_own_label():
    df = _frame()
    out = oof_target_encode(df, "OrgId")
    solo = out.filter(pl.col("OrgId") == "solo").row(0, named=True)
    # its only incident is FP; with no other rows for this org it must get the global prior
    assert solo["te_OrgId_TP"] == pytest.approx(0.30)
    assert solo["te_OrgId_BP"] == pytest.approx(0.50)
    assert solo["te_OrgId_FP"] == pytest.approx(0.20)


def test_unseen_value_gets_prior():
    enc = fit_target_encoder(_frame(), "OrgId")
    out = apply_target_encoder(pl.DataFrame({"OrgId": ["C"]}), "OrgId", enc)
    assert out.select(COLS).row(0) == pytest.approx((0.30, 0.50, 0.20))
    assert out.select(COLS).null_count().sum_horizontal().item() == 0


def test_encodings_are_probabilities():
    out = oof_target_encode(_frame(), "OrgId")
    sums = out.select(pl.sum_horizontal(COLS)).to_series()
    assert ((sums - 1.0).abs() < 1e-9).all()
