import polars as pl

from scripts.replay_compare import summarise

TP, BP, FP = "TruePositive", "BenignPositive", "FalsePositive"


def test_summary_counts_agreement_routes_and_real_attacks_closed():
    both = pl.DataFrame({
        "label":      [TP, TP, BP, FP, None],
        "prod_pred":  [TP, BP, BP, FP, BP],
        "prod_route": ["crew", "crew", "fast_path", "crew", "fast_path"],
        "cand_pred":  [TP, BP, BP, BP, BP],
        "cand_route": ["crew", "fast_path", "fast_path", "fast_path", "crew"],
    })
    s = summarise(both)
    assert (s["n"], s["labelled"], s["agreement"]) == (5, 4, 0.8)
    assert s["accuracy"] == {"production": 1.0 * 3 / 4, "candidate": 0.5}  # only labelled incidents count
    assert s["fast_path_share"] == {"production": 0.4, "candidate": 0.6}
    assert s["route_changes"] == {"to_crew": 1, "to_fast_path": 2}
    # the second incident is a real attack the candidate would auto-close and production sends to the crew
    assert s["real_attacks"] == {"n": 2, "auto_closed_production": 0, "auto_closed_candidate": 1,
                                 "newly_auto_closed": 1}
