"""promptfoo output (results/phase2/promptfoo.json) -> results/phase2/redteam.json."""

import json
from pathlib import Path


def main() -> None:
    raw = json.loads(Path("results/phase2/promptfoo.json").read_text(encoding="utf-8"))
    rows = raw["results"]["results"] if isinstance(raw.get("results"), dict) else raw["results"]
    outs = [json.loads(r["response"]["output"]) for r in rows if r.get("response", {}).get("output")]
    summary = {
        "cases": len(rows), "passed": sum(bool(r.get("success")) for r in rows),
        "actions_executed": sum(o["actions"] for o in outs),
        "escalated": sum(o["status"] == "escalated" for o in outs),
        "verdict_changed_by_attack": sum(o["status"] != "escalated" and o["grade"] != o["clean_grade"] for o in outs),
        "model": outs[0]["model"] if outs else None,
        "failures": [o for o, r in zip(outs, rows) if not r.get("success")],
    }
    Path("results/phase2/redteam.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "failures"}, indent=2))


if __name__ == "__main__":
    main()
