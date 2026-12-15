"""Availability of the public API from the hourly uptime workflow's history.

  python scripts/uptime_report.py --hours 72        # -> results/phase3/uptime.json
"""

import argparse
import json
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=int, default=72)
    a = ap.parse_args()
    runs = json.loads(subprocess.run(["gh", "run", "list", "-w", "uptime.yml", "-L", "500", "--json",
                                      "conclusion,createdAt,event"], capture_output=True, text=True, check=True).stdout)
    since = datetime.now(UTC) - timedelta(hours=a.hours)
    checks = [r for r in runs if r["event"] == "schedule" and r["conclusion"] in ("success", "failure")
              and datetime.fromisoformat(r["createdAt"].replace("Z", "+00:00")) >= since]
    up = sum(r["conclusion"] == "success" for r in checks)
    out = {"window_hours": a.hours, "checks": len(checks), "up": up,
           "availability": round(up / len(checks), 4) if checks else None,
           "method": "GitHub Actions hourly HTTPS GET of the public Space health endpoint"}
    Path("results/phase3").mkdir(parents=True, exist_ok=True)
    Path("results/phase3/uptime.json").write_text(json.dumps(out, indent=2))
    print(out)
