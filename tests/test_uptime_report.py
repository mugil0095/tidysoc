from datetime import UTC, datetime, timedelta

from scripts.uptime_report import summarise

NOW = datetime(2026, 12, 17, 12, tzinfo=UTC)


def _run(hours_ago, conclusion="success", event="schedule"):
    return {"event": event, "conclusion": conclusion,
            "createdAt": (NOW - timedelta(hours=hours_ago)).strftime("%Y-%m-%dT%H:%M:%SZ")}


def test_availability_comes_with_how_many_of_the_hourly_checks_ran():
    runs = [_run(1), _run(5, "failure"), _run(30), _run(80),  # the last is outside the window
            _run(2, event="workflow_dispatch"), _run(3, "cancelled")]  # manual runs and cancellations do not count
    out = summarise(runs, hours=72, now=NOW)
    assert (out["checks"], out["up"], out["expected_checks"]) == (3, 2, 72)
    assert out["availability"] == 0.6667 and out["coverage"] == 0.042


def test_no_checks_give_no_availability():
    assert summarise([], hours=72, now=NOW)["availability"] is None
