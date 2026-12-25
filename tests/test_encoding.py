import polars as pl
import pytest

from triagecrew.data.columns import BP, FP, TP
from triagecrew.features.encoding import (
    apply_target_encoder,
    as_new_customers,
    by_value,
    fit_target_encoder,
    oof_target_encode,
)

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


def test_copies_look_the_way_the_app_scores_a_new_customers_incidents(make_evidence):
    from triagecrew.features.incident import build_incident_features
    from triagecrew.score import Scorer

    grades, vocabs = [TP, BP, FP, FP], {"Category": [], "EntityType": [], "SuspicionLevel": [], "LastVerdict": [], "mitre": []}
    evidence = make_evidence([{"OrgId": org, "IncidentId": 100 * org + i, "AlertId": i, "DetectorId": i % 2,
                               "Timestamp": "2024-06-04T06:00:00.000Z", "IncidentGrade": grades[(i + org) % (2 + org)]}
                              for org, size in ((1, 40), (2, 7), (0, 3)) for i in range(size)])
    feats, _ = build_incident_features(evidence.lazy(), vocabs)
    cols = ("OrgId", "top_detector")
    copies = as_new_customers(feats, cols, grades=(0, 5), each=4)
    # up to 4 of each organisation without a grade, then as many after its first 5: only 2 are left of 7, none of 3
    assert dict(copies.group_by("OrgId").len().iter_rows()) == {"1": 8, "2": 6, "0": 3}
    assert dict(as_new_customers(feats, cols, grades=(5,), each=4).group_by("OrgId").len().iter_rows()) == {"1": 4, "2": 2}

    names = [f"te_{c}_{s}" for c in cols for s in ("TP", "BP", "FP")]
    encoders = {c: (e := fit_target_encoder(feats, c)) | {"table": by_value(e["table"], c)} for c in cols}
    app = Scorer(vocabs, names, encoders, 0.0, None, None)
    for (org,), rows in as_new_customers(feats, cols, grades=(5,), each=99).group_by("OrgId"):
        ours, incident = pl.col("OrgId") == org, pl.col("IncidentId")  # the ones that are not copied are the graded ones
        history = app.with_history(evidence.lazy().filter(ours & ~incident.is_in(rows["IncidentId"].implode())))
        same = history.matrix(evidence.lazy().filter(ours & incident.is_in(rows["IncidentId"].implode())))[1]
        assert rows.sort("IncidentId").select(names).to_numpy() == pytest.approx(same)
    none = as_new_customers(feats, cols, grades=(0,)).select(names).unique()
    assert none.row(0) == pytest.approx(tuple(encoders["OrgId"]["prior"][g] for g in (TP, BP, FP)) * 2) and none.height == 1
