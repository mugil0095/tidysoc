"""Availability of the public API from the hourly uptime workflow's history.

  python scripts/uptime_report.py --hours 72        # -> results/phase3/uptime.json

GitHub runs scheduled workflows best-effort and drops many of them, so the report also says how many of the
expected hourly checks actually ran (`coverage`); an availability from a handful of checks means little.
"""

import argparse
import json
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path


def summarise(runs: list[dict], hours: int, now: datetime) -> dict:
    since = now - timedelta(hours=hours)
    checks = [r for r in runs if r["event"] == "schedule" and r["conclusion"] in ("success", "failure")
              and datetime.fromisoformat(r["createdAt"].replace("Z", "+00:00")) >= since]
    up = sum(r["conclusion"] == "success" for r in checks)
    return {"window_hours": hours, "checks": len(checks), "expected_checks": hours,
            "coverage": round(len(checks) / hours, 3), "up": up,
            "availability": round(up / len(checks), 4) if checks else None,
            "method": "GitHub Actions hourly HTTPS GET of the public Space health endpoint (best-effort schedule)"}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=int, default=72)
    a = ap.parse_args()
    runs = json.loads(subprocess.run(["gh", "run", "list", "-w", "uptime.yml", "-L", "500", "--json",
                                      "conclusion,createdAt,event"], capture_output=True, text=True, check=True).stdout)
    out = summarise(runs, a.hours, datetime.now(UTC))
    Path("results/phase3").mkdir(parents=True, exist_ok=True)
    Path("results/phase3/uptime.json").write_text(json.dumps(out, indent=2))
    print(out)
    if out["coverage"] < 0.9:
        print(f"warning: only {out['checks']} of {out['expected_checks']} hourly checks ran; do not publish this "
              "availability as a measured figure")
