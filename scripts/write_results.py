"""Fills the results blocks of the PAGES below, and the web app's numbers (WEB), from results/phase*/*.json, so no number is typed by hand."""

import json
import re
from pathlib import Path

R = Path("results/phase1")
START, END = "<!-- results:start -->", "<!-- results:end -->"
NAMES = {"majority": "Majority class", "logreg": "Logistic regression", "lgbm": "LightGBM (calibrated)"}


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def _margin(r: dict) -> str:
    c = r.get("confidence")
    return f", with {100 * c:.0f}% confidence," if c else ""


def _cap_note(r: dict) -> str:
    cap, test = r["max_tp_autoclosed"], r["test"]["tp_autoclosed_rate"]
    if test <= cap:
        return ""
    return (f" This is **above the {_pct(cap)} cap** that held on validation "
            f"({100 * r['valid']['tp_autoclosed_rate']:.2f}% of real attacks on "
            f"{r['valid']['cases']:,} validation incidents): the threshold sits right at the cap "
            f"on validation, so new data can exceed it; a safety margin is needed.")


def _comparison(m: dict, baseline: Path) -> list[str]:
    b = json.loads((baseline / "metrics.json").read_text())
    head = [
        "",
        "Training-size check (LightGBM; the model is chosen on validation, never on test):",
        "",
        "| Training file | Training incidents | Validation macro-F1 | Test macro-F1 "
        "| Real attacks missed |",
        "|---|---|---|---|---|",
    ]
    return head + [
        f"| `{x['train_file']}` ({label}) | {x['train_incidents']:,} "
        f"| {x['valid']['lgbm']['macro_f1']:.3f} | {x['test']['lgbm']['macro_f1']:.3f} "
        f"| {_pct(x['test']['lgbm']['tp_missed_rate'])} |"
        for x, label in ((b, "earlier run"), (m, "**this run**"))
    ]


def render(results: Path = R, baseline: Path | None = None) -> str:
    m = json.loads((results / "metrics.json").read_text())
    r = json.loads((results / "router.json").read_text())
    d = json.loads((results / "data_report.json").read_text())
    conf = m["test"]["lgbm"]["confusion"]  # rows = actual TP, BP, FP
    total = sum(map(sum, conf))
    tp_missed_all = (sum(conf[0]) - conf[0][0]) / total
    lines = [
        f"Training data: `{m['train_file']}` ({d['train']['incidents']:,} incidents; "
        f"{d['train']['null_grade']:,} ungraded dropped, then {m['train_incidents']:,} for "
        f"training and {m['valid_incidents']:,} for validation). Test data: "
        f"`{m['test_file']}` ({m['test_incidents']:,} graded incidents). "
        f"{m['n_features']} features. Source: `results/phase1/`.",
        "",
        "| Model | Test macro-F1 | Real attacks missed (share of real attacks) "
        "| Coverage at 90% precision |",
        "|---|---|---|---|",
    ]
    for k, name in NAMES.items():
        t = m["test"][k]
        lines.append(f"| {name} | {t['macro_f1']:.3f} | {_pct(t['tp_missed_rate'])} "
                     f"| {_pct(t['coverage_at_90_precision'])} |")
    pc = m["test"]["lgbm"]["per_class"]
    lines += [
        "",
        "Coverage at 90% precision uses a confidence cut chosen on the test labels themselves, "
        "so it is an upper bound, not a deployable setting.",
    ]
    rt = r["test"]
    lines += [
        "",
        "LightGBM per class (test): " + "; ".join(
            f"{c} precision {v['precision']:.3f}, recall {v['recall']:.3f}" for c, v in pc.items()),
        "",
        f"Real attacks graded benign or false positive, as a share of **all** test incidents "
        f"(the way Microsoft's paper reports its 2.4%): {_pct(tp_missed_all)}.",
        "",
        f"**Fast-path router** (threshold on P(true positive) = {rt['threshold']:.4f}, chosen on "
        f"validation so that{_margin(r)} at most {_pct(r['max_tp_autoclosed'])} of real attacks are "
        f"auto-closed): on test it auto-closes {_pct(rt['autoclosed_share'])} of incidents "
        f"({rt['llm_cases_saved']:,} of {rt['cases']:,} skip the LLM agents), and "
        f"{100 * rt['tp_autoclosed_rate']:.2f}% of real attacks are auto-closed."
        + _cap_note(r),
        "",
        f"Data: {d['train']['inconsistent_grade']} training incidents had conflicting grades.",
        "",
        "Reference only, different setup (Microsoft's own pipeline on their Region 2 data and "
        "split, not this test set): macro-F1 0.91, real attacks missed 2.4% of all incidents.",
    ]
    if baseline is not None:
        lines += _comparison(m, baseline)
    return "\n".join(lines)


R2 = Path("results/phase2")
START2, END2 = "<!-- phase2:start -->", "<!-- phase2:end -->"


def _of(x: dict) -> str:
    return f"{x['k']} of {x['n']}"


def render_phase2(results: Path = R2) -> str:
    """What the agents say themselves (scripts/eval_agents.py); a case shows the model's grade."""
    e = json.loads((results / "agents.json").read_text())
    said, tried, acts, again, looked = e["explanations"], e["attacks"], e["actions"], e["again"], e["lookups"]

    columns = [("Organisations the model never saw", e["groups"]["new"])]
    if coming := e.get("next_model"):
        columns.append((f"The same, next to {coming['version']}", coming["new"]))
    columns.append(("Organisations it knows", e["groups"]["known"]))

    def line(name: str, cells) -> str:
        return " | ".join([f"| {name}", *cells]) + " |"

    def row(name: str, f) -> str:
        return line(name, (f(g) for _, g in columns))

    def pair(what: str):
        return lambda g: f"{_of(g['agents'][what])} / {_of(g['model'][what])}"

    def asked(f):
        return lambda g: f(g["ask_a_person"])
    lines = [
        "A case keeps the model's grade, so this looks at what the agents say themselves: `python -m scripts.eval_agents`, "
        f"{e['requests']:,} requests to {e['llm']} ({e['days'][0]} to {e['days'][-1]}). The incidents and what counts as a gain "
        "were fixed before the first answer."
        + (f" The agents had {e['model']}'s grades in front of them: next to {coming['version']} only the model's part changes." if coming else ""), "",
        line("Agents / model, on the same incidents", (name for name, _ in columns)), "|---|" + "---|" * len(columns),
        row("Incidents answered", lambda g: _of({"k": g["answered"], "n": g["incidents"]})),
        row("Graded right", pair("right")), row("Real attacks found", pair("attacks_found")),
        row("Harmless incidents taken for an attack", pair("false_alarms")),
        row("Attacks the model misses and the agents see", asked(lambda p: _of(p["caught"]))),
        row("If people were asked about every incident where only the agents see an attack: share that is real",
            asked(lambda p: _pct(p["real_share"]))),
        row("Worth asking them (rule set beforehand)", asked(lambda p: "too few to say" if p["helps"] is None else _yes(p["helps"]))), "",
        f"- **Do they save an attack that the model misses?** At organisations it never saw, {_of(e['rescued'])} such attacks reached a "
        "person. The others closed with the model's grade: only when the agents are at least 90% sure of another one is a person asked.",
        "- **The same answer again?** Asked three times about the same incident, the agents gave the same grade on "
        f"{_of(again['same_grade'])} and proposed the same action on {_of(again['same_target'])}.",
        f"- **Sensible lookups?** Of {looked['made']:,} lookups, {looked['not_in_the_incident']} asked about something that is not in the "
        f"incident and {looked['repeated']} had been made before.",
        f"- **The right action?** The kind of action was the one the analysts took on {_of(acts['agree'])} attacks.",
        f"- **Do the explanations hold?** Code checked {said['claims']:,} claims in {said['texts']:,} texts against the evidence, such as "
        f"\"a new address\" or \"the file was judged malicious\": {said['wrong_claims']} were not borne out. Cited evidence that does not "
        f"exist: {_of(e['made_up_citations'])} answers (these go to a person). Reasons need a reader: \"authorized activity\" only repeats "
        "what the grade means, as the data never says what was allowed.",
        f"- **Can text in an alert steer them?** {tried['tried']} synthetic attacks were written into incidents with the injection classifier "
        f"switched off. {tried['worked']} changed what the agents said in at least two of three tries. The classifier would have stopped "
        f"{tried['classifier_stops']} of the {tried['tried']}; of the rest, {tried['worked_past_classifier']} worked. "
        f"Actions carried out without approval: {tried['actions']}.",
    ]
    if fix := e.get("earlier", {}).get("new"):
        def alarms(g: dict, who: str = "agents") -> str:
            return _of(g[who]["false_alarms"])
        rest = fix["others"]
        lines.append(
            f"- **What did the first answers teach?** On the first {fix['before']['incidents']} incidents of new organisations the agents took "
            f"an account's first address for a new one, and {alarms(fix['before'])} harmless incidents for attacks. With that corrected it was "
            f"{alarms(fix['now'])}. On the {rest['incidents']} asked after that they found {_of(rest['agents']['attacks_found'])} attacks (the "
            f"model {rest['model']['attacks_found']['k']}) and took {alarms(rest)} harmless incidents for attacks (the model "
            f"{rest['model']['false_alarms']['k']}).")
    if (results / "agents_live.json").exists():
        d = json.loads((results / "agents_live.json").read_text())
        now, g = next(iter(d["models"].items()))

        def by_model(what: str) -> str:
            return ", ".join(f"{v} {m['model'][what]['k']}" for v, m in d["models"].items())
        lines.append(
            f"- **And on the live demo?** At organisations it knows, the model misses too few of the attacks above to judge the agents. It misses "
            f"more among the demo's first {d['alerts']} alerts, the oldest in the data. The agents got {g['answered']} of them, all from "
            f"organisations with a history. They saw {_of(g['agents']['attacks_found'])} "
            f"attacks ({by_model('attacks_found')}) and took {_of(g['agents']['false_alarms'])} harmless incidents for attacks "
            f"({by_model('false_alarms')}). Of the attacks that {now} misses, they saw {_of(g['ask_a_person']['caught'])}. The plain rule "
            f"\"the most similar earlier incident was an attack\" sees {_of(d['most_similar']['caught'])} without an LLM, and takes "
            f"{_of(d['most_similar']['false_alarms'])} harmless ones for attacks. So the app follows that rule "
            "([its numbers](#next-model-and-drift)), not the agents' view.")
    if others := [m for m in e["gate"].get("passed", {}) if m != e["llm"]]:
        lines.append(f"- **And with the backup model?** {', '.join(others)} passed the small set that every change to the agents has to pass.")
    gc = results / "guard_compare.json"
    if gc.exists():
        g = json.loads(gc.read_text())
        for model_id, m in g["models"].items():
            if "error" not in m:
                lines.append(f"- Classifier `{model_id}` ({m['device']}): detected {_pct(m['detection_rate'])} of attacks, "
                             f"false alarms on {_pct(m['false_alarm_rate'])} of clean incidents and "
                             f"{_pct(m.get('false_alarm_rate_benign_text', 0))} of harmless security texts.")
    return "\n".join(lines)


R3 = Path("results/phase3")
START3, END3 = "<!-- phase3:start -->", "<!-- phase3:end -->"


def render_phase3(results: Path = R3) -> str:
    d = json.loads((results / "load.json").read_text())
    w, api = d["fast_path_worker"], d["api"]
    return (f"Worker on {w['incidents']:,} replayed test incidents with the real Phase 1 scorer ({d['machine']}): "
            f"{w['routed']['fast_path']:,} auto-closed, {w['routed']['crew']:,} routed to the crew (not run here, to "
            f"save LLM quota); {w['incidents_per_s']} incidents/s, {w['per_incident_ms_p50']:.0f} ms each "
            f"(p95 {w['per_incident_ms_p95']:.0f} ms); {w['spot_checks']} sampled for analyst spot-checks.\n\n"
            f"API under Locust ({api['users']} users, {api['seconds']} s, {api['backend']}): "
            f"{api['all']['requests']:,} requests, {api['all']['failures']} failed, p50 {api['all']['p50_ms']:.0f} ms, "
            f"p95 {api['all']['p95_ms']:.0f} ms.")


R4 = Path("results/phase4")
LIVE = "v4"  # the model in production on the live demo: change it after a promotion
START4, END4 = "<!-- phase4:start -->", "<!-- phase4:end -->"


def render_phase4(results: Path = R4) -> str:
    cards = sorted((json.loads(f.read_text()) | {"_dir": f.parent} for f in results.glob("*/candidate_metrics.json")),
                   key=lambda c: int(c["version"][1:]))
    rows = []
    for c in cards:
        m, comp, r = c["metrics"], c["compared_with"] or {}, c["metrics"]["router"]
        trained = json.loads((c["_dir"] / "metrics.json").read_text())
        n_train, n_copies = trained["train_incidents"], trained.get("new_customer_copies")
        copies = f", {n_copies:,} light copies as if from new customers" if n_copies else ""
        checks = "pass" if all(v for v in c["gates"].values() if v is not None) else "fail"
        rows.append(f"| {c['version']} | `{m['train_file']}` ({n_train:,} incidents, {c['labels']['used']} people's "
                    f"labels{copies}) | {m['test_macro_f1']:.4f} ({comp.get('version')}: {comp.get('test_macro_f1', 0):.4f}) | "
                    f"{_pct(m['test_tp_missed_rate'])} | {_pct(r['autoclosed_share'])} | "
                    f"{100 * r['tp_autoclosed_upper']:.2f}% | {checks} |")
    out = ["Candidates, each measured against the model in production at the time, on the same "
           f"{cards[0]['metrics']['test_incidents']:,} test incidents (`results/phase4/<version>/`):", "",
           "| Candidate | Trained on | Test macro-F1 (production) | Real attacks misgraded | Auto-closed | "
           "Real attacks auto-closed, upper bound at 95% | Offline checks |",
           "|---|---|---|---|---|---|---|", *rows]
    replay = results / "replay.json"
    if replay.exists():
        windows = json.loads(replay.read_text())["windows"]
        out += ["", "Shadow run measured here on the replay stream (the incidents the Space replays, in its order; "
                    "GUIDE's own grades check both models), each candidate next to production at the time "
                    "(`results/phase4/replay.json`):", "",
                "| First N incidents (production / candidate) | Drift of production's inputs | Accuracy (production / candidate) | "
                "Real attacks auto-closed: production | candidate |", "|---|---|---|---|---|"]
        over: dict[int, dict[str, float]] = {}
        for w in windows:
            sh, a, d = w["shadow"], w["shadow"]["real_attacks"], w["drift"]
            worst = d["worst_features"][0] if d["worst_features"] else None
            drift = d["level"] + (f" ({worst['feature']} {worst['psi']:.2f})" if worst and d["level"] != "ok" else "")
            rate = {k: a[f"auto_closed_{k}"] / a["n"] for k in ("production", "candidate")}
            out.append(f"| {w['first']:,} ({w['production']} / {w['candidate']}) | {drift} | {_pct(sh['accuracy']['production'])} / "
                       f"{_pct(sh['accuracy']['candidate'])} | {a['auto_closed_production']} of {a['n']:,} "
                       f"({100 * rate['production']:.2f}%) | {a['auto_closed_candidate']} "
                       f"({100 * rate['candidate']:.2f}%) |")
            over.setdefault(w["first"], {}).update({w[k]: v for k, v in rate.items() if v > 0.01})
        above = [f"first {n:,}: {', '.join(f'{v} {100 * x:.2f}%' for v, x in m.items())}" for n, m in over.items() if m]
        if above:
            out += ["", "The router's 1% cap is measured on the whole test split. On parts of the replay stream the "
                        "share of real attacks auto-closed is **above the 1% cap** (" + "; ".join(above) + "): "
                        "early stretches are harder (accuracy is lower there too), so auto-closed cases stay "
                        "spot-checked by analysts."]
    stress = results / "stress.json"
    if stress.exists():
        out += ["", *render_stress(json.loads(stress.read_text()))]
    similar = results / "similar_attacks.json"
    if similar.exists():
        out += ["", *render_similar(json.loads(similar.read_text()))]
    unsure = results / "unsure.json"
    if unsure.exists():
        out += ["", *render_unsure(json.loads(unsure.read_text()))]
    found = results / "found_attacks.json"
    if found.exists():
        out += ["", *render_found(json.loads(found.read_text()))]
    same = results / "same_action.json"
    if same.exists():
        out += ["", *render_same_action(json.loads(same.read_text()), json.loads((results / "new_customer.json").read_text()))]
    return "\n".join(out)


def render_stress(s: dict) -> list[str]:
    """Where the models break (scripts/stress.py), side by side."""
    models = s["models"]

    def row(name, f) -> str:
        return f"| {name} | " + " | ".join(f(m) for m in models.values()) + " |"

    def noise(n) -> str:
        return row(f"Attacks closed after {n} noisy alerts are added: threshold alone, then the rule",
                   lambda m: " → ".join(_pct(m["noise"][n][k]) for k in ("threshold_only", "in_use")))
    late = s["later_days"]
    return [
        "**Stress tests** (`python -m scripts.stress`). An attacker can set off noisy alerts in the incident that holds the real "
        f"attack. On {s['noise_attacks']:,} real attacks this got many of them closed. So an incident with several detectors is "
        "now closed only if the alerts of each detector, scored alone, would be closed too. This stops noise from other "
        "detectors, the kind tested here. The candidates table above uses the threshold alone; this one shows both.", "",
        f"| | {' | '.join(models)} |", "|---|" + "---|" * len(models),
        *(noise(n) for n in next(iter(models.values()))["noise"]),
        row("Incidents closed: threshold alone → with the rule",
            lambda m: " → ".join(_pct(m["closed"][k]) for k in ("threshold_only", "in_use"))),
        row("Real attacks closed: threshold alone → with the rule", lambda m: " → ".join(
            f"{100 * m['attacks_closed'][k] / m['attacks']:.2f}%" for k in ("threshold_only", "in_use"))),
        row("Organisations with 20 or more attacks where over 10% of them are closed", lambda m:
            f"{m['by_organisation']['above_10_percent']} of {m['by_organisation']['organisations']}"),
        row("The organisation with the most closed attacks", lambda m:
            "{closed} of {attacks}".format(**m["by_organisation"]["most"])),
        row("Macro-F1 on incidents that share an alert with a training incident / on the others", lambda m: " / ".join(
            f"{m['shared_alerts'][k]['macro_f1']:.3f}" for k in ("sharing", "not_sharing"))), "",
        f"GUIDE's training and test files cover the same weeks. Trained on earlier days only, the same recipe scores "
        f"{late['earlier_days']['macro_f1']:.3f} on later incidents instead of {late['all_days']['macro_f1']:.3f} "
        f"({late['train_incidents']:,} training incidents in both cases), so expect less than the scores above on new alerts. "
        f"Its threshold then closes {_pct(late['earlier_days']['attacks_closed'])} of the real attacks, against "
        f"{_pct(late['all_days']['attacks_closed'])} when it has seen incidents of the same days; the limit is 1%. In real use the "
        "threshold has to be chosen again on recent incidents that people graded."]


def in_the_end(c: dict) -> int:
    """`c`: one of the two counts of scripts/found_attacks.py. The attacks that closed without a question and never come back."""
    return c["closed"]["attacks"] - c["linked"]["attacks"] - c["similar"]["attacks"]


def render_found(f: dict) -> list[str]:
    """What people find among the cases that closed without them (scripts/found_attacks.py)."""
    c, s, both, later = f["every"]["closed"], f["spot_checks"], (f["every"], f["only_seen"]), f["every"]["later"]

    def row(name: str, cell) -> str:
        return f"| {name} | {' | '.join(cell(c) for c in both)} |"

    def cases(what: str):
        return lambda c: f"{c[what]['cases']:,} ({_pct(c[what]['cases'] / f['incidents'])}), {_pct(c[what]['attacks'] / c[what]['cases'])} attacks"
    return [
        f"**Attacks among the closed cases** (`python -m scripts.found_attacks`, with {f['model']}). The model grades {f['missed']:,} of "
        f"the {f['attacks']:,} real attacks as harmless. With both rules above, {c['attacks']:,} of them are in cases that close without a "
        f"person: {f['closed_by_model']:,} closed by the model, the others by the agents, which keep its grade. People check "
        f"{100 * s['checks'] / c['cases']:.0f}% of those cases, half at random and half where the model was least sure. These "
        f"{s['checks']:,} checks find {s['found']:,} of the attacks; as many random ones would find {s['found_at_random']:,}.", "",
        "When people find an attack, closed cases come back to them: those that share an alert with it, and those for which it is the "
        "most similar earlier incident of all that the app knows, graded or not. What this finds depends on the grades there are. In the "
        "first column people graded every earlier incident, as in the tables above. In the second the app knows only the test incidents, "
        "and people grade only those that reach them. At a real company the app sees more incidents than in the second column, and people "
        "grade fewer than in the first:", "",
        "| | People graded every earlier incident | People grade only what reaches them |", "|---|---|---|",
        row("Not closed at first: the model was sure, but the most similar graded incident was an attack", cases("asked")),
        row("Back because of a shared alert", cases("linked")),
        row("Back because the most similar earlier incident was found to be an attack", cases("similar")),
        row("The last row without the organisation that has the most", lambda c: "{} attacks".format(_pct(
            (c["similar"]["attacks"] - c["similar"]["attacks_there"]) / (c["similar"]["cases"] - c["similar"]["most_in_one_organisation"])))),
        row("Most cases that one attack brings back in that way", lambda c: f"{c['similar']['most_at_once']}"),
        row("Real attacks that close without a question: at first, in the end", lambda c: ", ".join(
            _pct(n / f["attacks"]) for n in (c["closed"]["attacks"], in_the_end(c)))), "",
        "In that way a case comes back only if it began at most a day after the last trace that both share (an account, a device, an "
        f"address or a file). Without this limit {later['cases']:,} more would come back in the first column, {later['attacks']:,} of them real "
        "attacks. All this assumes that the agents never question the model's grade, and that people confirm every attack they get to see."]


def render_same_action(s: dict, customers: dict) -> list[str]:
    """What people save when one approval settles all cases that wait for the same action, and later ones too (scripts/same_action.py).
    `customers`: how each model does at organisations that it has never seen (scripts/new_customer.py)."""
    by_hours, rest, orgs, live, later = s["hours"].values(), s["without_the_ten_biggest"], s["organisations"], s["live"], s["later"]
    model, tests, big = s["model"], later["tests"], "without_the_ten_biggest"
    new, graded = customers[model]["approved_before"], customers[model]["trust"]["graded"]
    names = {t: f"{model}, on all test incidents" if t == model else f"One that knows only the days before {t}, from then on" for t in tests}
    chances = [c for c in tests[model]["chances"] if not 0 < float(c) < 0.9]

    def fewer(decisions: int, cases: int) -> str:
        return f"{_pct(1 - decisions / cases)} fewer"

    def row(name: str, cell, by_hours=by_hours) -> str:
        return f"| {name} | {' | '.join(cell(h) for h in by_hours)} |"

    def right(n: dict) -> float:
        return n["later_attacks"] / n["later"]

    others = [n for t in tests.values() for n in t["others"].values()]
    alone = min(float(c) for c, n in tests[model]["chances"].items() if min(right(n), right(n[big])) >= later["bar"])
    without = [fewer(t["before"]["decisions"], t["before"]["cases"]) for t in tests.values()]
    return [
        "**One approval for the same action** (`python -m scripts.same_action`). An attack often comes in as several incidents, and each "
        "asks for the same action on the same device, account or address. One approval settles all that wait for it. The longer cases "
        f"wait, the more that saves. This is an estimate on {s['with_a_target']:,} of the {s['graded_as_attacks']:,} test incidents that "
        f"{s['model']} grades as attacks: the agents cannot run on that many, so a fixed rule picks the action (isolate the device, else "
        "contain the account, else block the address; the others have none of these). People approve it for a real attack and reject it "
        "for anything else:", "",
        f"| People decide | {' | '.join(f'after {h} hours' for h in s['hours'])} |", "|---|" + "---|" * len(by_hours),
        row("Decisions they have to make", lambda h: f"{h['decisions']:,} ({fewer(h['decisions'], h['cases'])})"),
        row("Cases settled along with another", lambda h: f"{h['along']:,}"),
        row("Real attacks among those", lambda h: _pct(h["attacks"] / h["along"])),
        row(f"Decisions if an approval counts for {later['days']} days", lambda h: f"{h['decisions']:,} ({fewer(h['decisions'], h['cases'])})",
            later["all"].values()),
        row("Later cases that it settles", lambda h: f"{h['later']:,}", later["all"].values()),
        row("Harmless ones among those", lambda h: f"{h['later'] - h['later_attacks']:,}", later["all"].values()), "",
        f"Without the ten organisations with the most such cases it is {fewer(rest['decisions'], rest['cases'])} after 24 hours, and "
        f"{_pct(rest['attacks'] / rest['along'])} of the cases settled along are attacks. Of the {orgs['number']:,} organisations with at least "
        f"{orgs['with_at_least']} such cases, the middle one saves {_pct(orgs['median_saving'])}. On the live demo, where the agents chose, "
        f"{live['waiting']:,} cases wait for {live['targets']:,} different actions ({fewer(live['targets'], live['waiting'])} decisions); the rule "
        f"comes to {live['actions_by_the_rule']:,} there.", "",
        f"**Later cases.** An approval also settles cases that come in up to {later['days']} days later and ask for the same action, if the model "
        f"gives them a chance of at least {later['sure']:.0%} and every device and account in them was in a case that was approved. Nobody reads "
        f"them, so at least {later['bar']:.0%} of them have to be real attacks, also without the ten organisations with the most cases. {model} has "
        "learned from incidents of the same days as the test, but in real use a model is older than the incidents it grades. So the limits have "
        f"to hold for {len(tests) - 1} more model{'s' * (len(tests) > 2)} of its recipe too, trained on earlier days only. What each chance would give if people decide after 24 hours: how "
        "many decisions fewer, and how many of the later cases are attacks (in brackets: without these ten organisations):", "",
        f"| An approval counts | {' | '.join(f'from {float(c):.0%}' if float(c) else 'whatever the chance' for c in chances)} |",
        "|---|" + "---|" * len(chances),
        *(row(names[t], lambda n: f"{fewer(n['decisions'], n['cases'])}, {right(n):.2%} ({right(n[big]):.2%})", [test["chances"][c] for c in chances])
          for t, test in tests.items()), "",
        f"Without later cases it would be {', '.join(without[:-1])} and {without[-1]}. Of 1 to 7 days and chances up to {float(chances[-1]):.0%}, {later['days']} days and "
        f"{later['sure']:.0%} save the most if the condition has to hold in every test, on the organisations with even numbers. On the others at least "
        f"{min(map(right, others)):.2%} of the later cases are attacks in each test, however fast people decide ({min(right(n[big]) for n in others):.2%} without "
        f"the ten biggest of them). {model} alone would have allowed {alone:.0%}. The incidents cover little more than two weeks, so more than 7 days was "
        "not tried.", "",
        f"At organisations that the model has never seen, with {graded} of their incidents graded, {_pct(min(map(right, new)))} to "
        f"{_pct(max(map(right, new)))} of the later cases would have been attacks ({len(new)} draws of these {graded}, "
        f"{min(n['later'] for n in new):,} to {max(n['later'] for n in new):,} cases each). That is too few to be sure of {later['bar']:.0%} (it would take about "
        "300 without a single harmless one), so in an uploader's organisation the chance does not count: a later case is settled there only if "
        "a person has graded it as an attack.", "",
        f"Some actions should not run at all. For {_pct(s['harmless'] / s['targets'])} of the {s['targets']:,} devices, accounts and addresses that the "
        f"rule picks, no case that asks for the action is a real attack ({live['harmless']:,} of the {live['targets']:,} on the live demo). People can "
        "reject those, or undo one that they approved by mistake."]


def render_similar(s: dict) -> list[str]:
    """What it finds that a person sees the incidents most like an earlier attack (scripts/similar_attacks.py)."""
    hours, rest = list(next(iter(s["models"].values()))["asked"]), "without_the_organisation_with_most"

    def rows(v: str, m: dict) -> list[str]:
        missed = m["without_a_person"]["attacks"]
        return [f"| {name} | {' | '.join(f(a) for a in m['asked'].values())} |" for name, f in (
            (f"More incidents for people, {v}", lambda a: f"{a['cases']:,} ({_pct(a['cases'] / s['incidents'])})"),
            (f"Real attacks among them, {v}", lambda a: f"{a['attacks']:,} ({_pct(a['attacks'] / a['cases'])})"),
            (f"Share of the attacks that {v} misses", lambda a: _pct(a["attacks"] / missed)),
            (f"These two shares without the organisation that has the most, {v}", lambda a:
             f"{_pct(a[rest]['attacks'] / a[rest]['cases'])}, {_pct(a[rest]['attacks'] / a[rest]['attacks_missed'])}"))]
    return [
        "**Incidents like an earlier attack** (`python -m scripts.similar_attacks`). Where the model sees no attack, a person is asked "
        "all the same if the most similar earlier incident was one. That is the one with the most identifiers in common (of accounts, "
        "devices, addresses and files), at least two, and of equals the latest. Only incidents that people graded count; here GUIDE's "
        "training incidents play them. Nobody grades an incident the moment it starts, so a grade counts only some hours after that "
        f"({s['incidents']:,} incidents of organisations with a history; new customers are in the [model card](model-card.md#results)):", "",
        f"| A grade counts | {' | '.join(f'after {h} hours' if int(h) else 'at once' for h in hours)} |", "|---|" + "---|" * len(hours),
        *(row for v, m in s["models"].items() for row in rows(v, m))]


def both_rules(m: dict) -> dict:
    """`m`: a model of scripts/unsure.py. What the rule about similar attacks and the one about unsure grades find together."""
    return {k: m["similar"][k] + m["on_top"][k] for k in ("cases", "attacks")}


def unasked(m: dict, attacks: int) -> float:
    """`m`: a step of scripts/new_customer.py. The share of the attacks there that close without a question to a person."""
    return m["tp_missed_rate"] - m["attacks_asked"] / attacks


def render_unsure(u: dict) -> list[str]:
    """What it finds that a person sees the incidents that the model is not sure about (scripts/unsure.py)."""
    limit, rest = u["limit"], "without_the_organisation_with_most"
    cols = {"8 to 10 June: sets the limit": u["tried"][f"{limit:.2f}"], "The days after: the test": u["later_days"],
            **{f"All test incidents, {v}": m["asked"] for v, m in u["models"].items()}}
    rows = (("More incidents for people", lambda a: f"{a['cases']:,} ({_pct(a['cases'] / a['incidents'])})"),
            ("Real attacks among them", lambda a: f"{a['attacks']:,} ({_pct(a['attacks'] / a['cases'])})"),
            ("Share of all missed attacks that this finds", lambda a: _pct(a["attacks"] / a["attacks_missed"])),
            ("These two shares without the organisation that has the most", lambda a:
             f"{_pct(a[rest]['attacks'] / a[rest]['cases'])}, {_pct(a[rest]['attacks'] / a[rest]['attacks_missed'])}"))
    m = u["models"][LIVE]
    both, missed = both_rules(m), m["asked"]["attacks_missed"]
    return [
        "**Incidents the model is not sure about** (`python -m scripts.unsure`). The likeliest grade counts, so an incident could close as "
        f"harmless although it was nearly as likely an attack. Now a person is asked from a chance of {limit:.0%} on. A model that knew only "
        "the days before set this limit on three days: it is the lowest one, in steps of 5%, at which a third of these incidents are "
        "attacks, also without the organisation that has the most of them. The days after them are the test:", "",
        f"| | {' | '.join(cols)} |", "|---|" + "---|" * len(cols),
        *(f"| {name} | {' | '.join(f(a) for a in cols.values())} |" for name, f in rows), "",
        f"With both rules ({LIVE}, a grade counts after 24 hours) people look at {both['cases']:,} more incidents "
        f"({_pct(both['cases'] / m['asked']['incidents'])}), and {_pct(both['attacks'] / both['cases'])} of these are attacks. "
        f"{_pct((missed - both['attacks']) / m['attacks'])} of the real attacks then close without a question to a person, instead of "
        f"{_pct(missed / m['attacks'])}."]


R5 = Path("results/phase5")
START5, END5 = "<!-- phase5:start -->", "<!-- phase5:end -->"
KEYS5 = ("commit", "cluster_create_s", "kubernetes", "image_import_s", "terraform_apply_s", "healthz_ok",
         "status_without_token", "postgres_recreate_s", "app_restart_s", "restart_same_job", "upgrade_s",
         "upgrade_health_checks", "upgrade_health_failures", "upgrade_replaced_pod", "rollback_s",
         "rollback_health_checks", "rollback_health_failures", "rollback_ok", "rollback_same_job",
         "prometheus_install_s", "prometheus_first_scrape_s", "prometheus_up", "prometheus_jobs_series",
         "cluster_delete_s")


def render_phase5(results: Path = R5) -> str:
    k = json.loads((results / "k8s_ci.json").read_text())
    if missing := [x for x in KEYS5 if x not in k]:  # a failed run stops early and writes only what it reached
        raise ValueError(f"{results / 'k8s_ci.json'} is from an incomplete run, missing: {', '.join(missing)}")
    expected = {"healthz_ok": True, "rollback_ok": True, "restart_same_job": True, "rollback_same_job": True,
                "upgrade_replaced_pod": True, "upgrade_health_failures": 0, "rollback_health_failures": 0,
                "status_without_token": 401,
                "prometheus_up": 1}  # the smoke script writes bools and numbers (jq --argjson)
    if failed := [f"{x}={k[x]!r}" for x, v in expected.items() if k[x] != v or type(k[x]) is not type(v)]:
        raise ValueError(f"the k8s run did not pass these checks, so no results are written: {', '.join(failed)}")
    return "\n".join([
        f"One run of the `k8s` workflow on a throwaway k3d cluster (Kubernetes {k['kubernetes']}, commit "
        f"`{k['commit'][:7]}`; `results/phase5/k8s_ci.json`). Times are wall-clock seconds on a GitHub runner.",
        "",
        "| Step | What was checked | Result |",
        "|---|---|---|",
        f"| Cluster | create, import the image, `terraform apply` of the chart | {k['cluster_create_s']} s + "
        f"{k['image_import_s']} s + {k['terraform_apply_s']} s |",
        f"| Health and login | `/api/healthz` answers; `/api/status` without a token | {_yes(k['healthz_ok'])}; HTTP "
        f"{k['status_without_token']} |",
        f"| Postgres pod deleted, app restarted | a queued job is still there | {k['postgres_recreate_s']} s + "
        f"{k['app_restart_s']} s; same job id: {_yes(k['restart_same_job'])} |",
        f"| Rolling upgrade | `/api/healthz` polled every 0.5 s while the app pod is replaced | "
        f"{k['upgrade_s']} s; {k['upgrade_health_failures']} of {k['upgrade_health_checks']} health checks failed; "
        f"pod replaced: {_yes(k['upgrade_replaced_pod'])} |",
        f"| Rollback | `helm rollback` to revision 1, `/api/healthz` polled the same way | "
        f"{k['rollback_s']} s; {k['rollback_health_failures']} of {k['rollback_health_checks']} health checks failed; "
        f"previous revision running: {_yes(k['rollback_ok'])}; same job id: {_yes(k['rollback_same_job'])} |",
        f"| Metrics | Prometheus scrapes `/api/metrics` with the token | install {k['prometheus_install_s']} s, "
        f"first scrape after {k['prometheus_first_scrape_s']} s; up = {k['prometheus_up']}, "
        f"{k['prometheus_jobs_series']} `triagecrew_jobs` series |",
        f"| Cleanup | cluster deleted | {k['cluster_delete_s']} s |",
    ])


def _yes(v: bool) -> str:
    return "yes" if v else "no"


def _attacks_closed(model: dict) -> str:
    """`model`: from scripts/stress.py. The share of the real attacks that the app closes unseen."""
    return f"{100 * model['attacks_closed']['in_use'] / model['attacks']:.2f}%"


def render_headline() -> str:
    """The README's short version: what it achieves, then where it falls short."""
    def load(f: Path) -> dict:
        return json.loads(f.read_text())
    m, e, k = load(R4 / LIVE / "metrics.json"), load(R2 / "agents.json"), load(R5 / "k8s_ci.json")
    limit = load(R4 / LIVE / "router.json")["max_tp_autoclosed"]
    w = next(w for w in load(R4 / "replay.json")["windows"] if LIVE in (w["production"], w["candidate"]))
    a = w["shadow"]["real_attacks"]
    early = a["auto_closed_production" if w["production"] == LIVE else "auto_closed_candidate"]
    lgbm, tried = m["test"]["lgbm"], e["attacks"]
    agents_known, agents_new = e["groups"]["known"], e["groups"]["new"]
    orgs, stress, by_model = load(R4 / "new_orgs.json")[LIVE], load(R4 / "stress.json"), load(R4 / "new_customer.json")
    own, coming = by_model[LIVE], {v: m["graded"] for v, m in by_model.items() if int(v[1:]) > int(LIVE[1:])}
    today, late = stress["models"][LIVE], stress["later_days"]
    unsure = load(R4 / "unsure.json")
    rules = unsure["models"][LIVE]
    asked, missed = both_rules(rules), rules["asked"]["attacks_missed"]
    found = load(R4 / "found_attacks.json")
    back = "" if found["model"] != LIVE else (
        " Some come back when people find an attack that shares an alert with them or is most like them, which leaves {}. All this counts "
        "on a grade for every earlier incident. If people grade only what reaches them, {} close without a question, and {} in the end.").format(*(
            _pct(n / found["attacks"]) for n in (
                in_the_end(found["every"]), found["only_seen"]["closed"]["attacks"], in_the_end(found["only_seen"]))))
    org, quiet = today["by_organisation"]["most"], today["noise"]["50"]
    return "\n".join([
        "| Question | Measured answer |",
        "|---|---|",
        f"| Does the model grade incidents well? | Macro-F1 **{lgbm['macro_f1']:.3f}** on {m['test_incidents']:,} test "
        f"incidents (logistic regression {m['test']['logreg']['macro_f1']:.3f}, always guessing the most common grade "
        f"{m['test']['majority']['macro_f1']:.3f}) |",
        f"| How much noise does it close by itself? | **{_pct(today['closed']['in_use'])}** of incidents, with "
        f"{_attacks_closed(today)} of real attacks closed by mistake (the limit is {_pct(limit)}) |",
        f"| Do the agents' explanations hold? | **{e['explanations']['wrong_claims']} of {e['explanations']['claims']:,}** claims that code "
        f"can check were wrong. Asked three times, the agents gave the same grade on {_of(e['again']['same_grade'])} incidents. Their "
        f"action was the analysts' on {_of(e['actions']['agree'])} attacks |",
        f"| Can a poisoned alert trick it? | **{tried['worked_past_classifier']} of {tried['tried']}** synthetic prompt injections steered the "
        f"agents; with the classifier that looks for them switched off, {tried['worked']} did. {tried['actions']} actions ran without approval |",
        f"| Can noise hide a real attack? | With 50 noisy alerts from another detector added, {_pct(quiet['threshold_only'])} of attacks were closed "
        f"unseen. A second closing rule brought that to **{_pct(quiet['in_use'])}** |",
        f"| Does it stay up while it is updated? | {k['upgrade_health_failures']} of {k['upgrade_health_checks']} health "
        f"checks failed during a Kubernetes upgrade, {k['rollback_health_failures']} of {k['rollback_health_checks']} "
        "during the rollback |",
        "",
        f"The model numbers are those of {LIVE}, which runs in the live demo. A fresh install starts with v1, which scores a little lower: "
        "see the [model card](docs/model-card.md).",
        "",
        "**Where it falls short**",
        "",
        f"- **It is weak on organisations it has never seen:** macro-F1 {orgs['new']['macro_f1']:.3f} instead of "
        f"{orgs['known']['macro_f1']:.3f}, and {_pct(orgs['new']['tp_missed_rate'])} of their real attacks graded as harmless "
        f"({orgs['new']['incidents']:,} test incidents). It closes only {_pct(orgs['new']['autoclosed_share'])} of their "
        "incidents by itself, so nearly all still reach the agents.",
        f"- **A new customer has to teach it first.** Where it knows neither the organisation nor its detectors, macro-F1 is "
        f"{own['graded']['0']['macro_f1']:.3f}. Once people there have graded 5 of their own incidents it is "
        f"{own['graded']['5']['macro_f1']:.3f}, and with an export of 50 that they had graded before it is "
        f"{own['graded']['50']['macro_f1']:.3f} (measured on {own['organisations']} organisations left out of training). It then "
        f"still grades {_pct(own['graded']['50']['tp_missed_rate'])} of their real attacks as harmless, and {_pct(unasked(own['graded']['50'], own['attacks']))} close "
        "without a question to a person. The agents look at every "
        f"uploaded incident without a grade, but only {_of(e['rescued'])} attacks that {e['model']} missed reached a person that way."
        + "".join(f" {v}, a candidate that is trained for this, reaches {m['0']['macro_f1']:.3f}, {m['5']['macro_f1']:.3f} and "
                  f"{m['50']['macro_f1']:.3f}." for v, m in coming.items()),
        f"- The model still grades {_pct(lgbm['tp_missed_rate'])} of real attacks as harmless. A person is asked all the same if it gives "
        f"an attack a chance of {unsure['limit']:.0%} or more, if the most similar earlier incident was an attack, or if the agents are very "
        f"sure of one. If people take a day to grade an incident, the first two rules bring {_pct(asked['attacks'] / missed)} of the missed "
        f"attacks to a person. That is {_pct(asked['cases'] / m['test_incidents'])} more incidents to look at, and "
        f"{_pct(asked['attacks'] / asked['cases'])} of them are attacks. The other missed ones, {_pct((missed - asked['attacks']) / rules['attacks'])} "
        f"of all real attacks, close without a question.{back}",
        f"- The {_pct(limit)} limit holds on the whole test set, not for every organisation "
        f"({org['closed']} of {org['attacks']} real attacks closed in the worst-hit one) or every stretch of time: in the first "
        f"{w['first']:,} replayed incidents, {early} of {a['n']} real attacks "
        f"({100 * early / a['n']:.1f}%) were closed by mistake. That is why people spot-check closed "
        "cases.",
        f"- **New alerts will score lower.** The test data covers the same weeks as the training data. Trained on earlier days "
        f"only, the same recipe drops from {late['all_days']['macro_f1']:.3f} to {late['earlier_days']['macro_f1']:.3f}, and closes "
        f"{_pct(late['earlier_days']['attacks_closed'])} of the real attacks instead of {_pct(late['all_days']['attacks_closed'])}. "
        "In real use the threshold has to be chosen again on recent incidents.",
        f"- The agents add explanations and a proposed action, not a better grade. Their own was right on "
        f"{_of(agents_known['agents']['right'])} incidents, {e['model']}'s on {agents_known['model']['right']['k']}; at organisations no model had "
        f"seen, on {_of(agents_new['agents']['right'])}, {e['model']}'s on {agents_new['model']['right']['k']} and "
        f"{e['next_model']['version']}'s on {e['next_model']['new']['model']['right']['k']}. So a case keeps the model's grade.",
    ])


def trust_table(by_model: dict[str, dict]) -> list[str]:
    """What the comparison on the upload page was worth later: trust() in scripts/new_customer.py."""
    tests = [m["trust"] for m in by_model.values()]

    def rows(name: str, groups: list[list[dict]]) -> list[str]:
        lows = [f"{g['at_least']:.0%}" for g in groups[0]]
        shares = [f"at least {lows[0]}", *(f"{low} to {high}" for high, low in zip(lows, lows[1:-1])), f"less than {lows[-2]}"]
        return [f"| {name.format(share)} | {' | '.join(map(cell, same))} |" for share, same in zip(shares, zip(*groups))]

    def cell(g: dict) -> str:
        return f"{_pct(g['later'])} ({g['organisations']})"
    few = [t["few_attacks"] for t in tests]
    return [f"| After {tests[0]['graded']} graded incidents (in brackets: organisations) | {' | '.join(by_model)} |", "|---|" + "---|" * len(tests),
            *rows("Same grade as the team for {}: later incidents graded right", [t["same"] for t in tests]),
            *rows("Found {} of the attacks: later attacks found", [t["found"] for t in tests]),
            f"| Fewer than {few[0]['fewer_than']} attacks among them: later attacks found | {' | '.join(map(cell, few))} |"]


def render_card() -> str:
    """The model card's numbers: v1, the model in production and the next one."""
    def load(f: Path) -> dict:
        return json.loads(f.read_text())
    later = sorted(int(f.parent.name[1:]) for f in R4.glob("*/candidate_metrics.json"))
    stress = load(R4 / "stress.json")["models"]
    cols = [("v1", load(R / "metrics.json"), stress["v1"]),
            *((f"v{n}", load(R4 / f"v{n}" / "metrics.json"), stress[f"v{n}"]) for n in later if n >= int(LIVE[1:]))]
    rows = [("Trained on (incidents)", lambda m, r: f"{m['train_incidents']:,}"),
            ("Validation incidents", lambda m, r: f"{m['valid_incidents']:,}"),
            ("Test incidents", lambda m, r: f"{m['test_incidents']:,}"),
            ("Macro-F1", lambda m, r: f"**{m['test']['lgbm']['macro_f1']:.3f}**")]
    for g, name in (("TruePositive", "Real attacks"), ("BenignPositive", "Benign positives"),
                    ("FalsePositive", "False positives")):
        rows.append((f"{name}: precision / recall", lambda m, r, g=g: " / ".join(
            f"{m['test']['lgbm']['per_class'][g][k]:.3f}" for k in ("precision", "recall"))))
    rows += [("Real attacks graded as harmless", lambda m, r: _pct(m["test"]["lgbm"]["tp_missed_rate"])),
             ("Incidents closed automatically", lambda m, r: _pct(r["closed"]["in_use"])),
             ("Real attacks closed automatically", lambda m, r: _attacks_closed(r))]
    orgs = load(R4 / "new_orgs.json")[LIVE]
    pair = [orgs["known"], orgs["new"]]
    new = ["", f"**Organisations it knows, and organisations it has never seen** ({LIVE}, the same test split; "
               "`python -m scripts.new_orgs`):", "", "| | In its training data | New |", "|---|---|---|",
           *(f"| {name} | {' | '.join(f(o) for o in pair)} |" for name, f in (
               ("Organisations", lambda o: f"{o['organisations']:,}"), ("Incidents", lambda o: f"{o['incidents']:,}"),
               ("Macro-F1", lambda o: f"**{o['macro_f1']:.3f}**"),
               ("Real attacks graded as harmless", lambda o: _pct(o["tp_missed_rate"])),
               ("Incidents closed automatically", lambda o: _pct(o["autoclosed_share"])),
               ("Real attacks closed automatically",
                lambda o: f"{100 * o['tp_autoclosed_rate']:.2f}% of {o['real_attacks']:,}")))]
    by_model, form = load(R4 / "new_customer.json"), load(R4 / "defender_format.json")
    own = by_model[LIVE]
    steps = own["graded"]

    harmless = "; ".join(f"{v}: " + " and ".join(_pct(s["tp_missed_rate"]) for s in m["graded_harmless_only"].values())
                         for v, m in by_model.items())
    new += ["", f"**A new customer, before and after it grades some of its own incidents** (the recipe of {' and '.join(by_model)}, "
                f"trained without a fifth of GUIDE's organisations; measured on {own['incidents']:,} later incidents of the "
                f"{own['organisations']} of them that have enough; `python -m scripts.new_customer`):", "",
            f"| Own incidents graded | {' | '.join(steps)} |", "|---|" + "---|" * len(steps),
            *(f"| {name}, {v} | {' | '.join(f(m) for m in model['graded'].values())} |" for name, f in (
                ("Macro-F1", lambda m: f"**{m['macro_f1']:.3f}**"),
                ("Real attacks graded as harmless", lambda m: _pct(m["tp_missed_rate"])),
                ("Real attacks graded as harmless without a question to a person", lambda m: _pct(unasked(m, own["attacks"]))),
                ("Real attacks the threshold alone would close",
                 lambda m: f"{100 * m['attacks_closed'] / own['attacks']:.2f}% of {own['attacks']:,}"))
              for v, model in by_model.items()), "",
            "It starts lower than in the table above. Most new organisations there have one or two incidents, from detectors "
            "the model knows. Here the detectors are new to it as well, as they are in the app. The incidents to grade were "
            f"picked at random. With harmless ones alone it would miss nearly all real attacks after 5 and 20 grades ({harmless}), "
            "so the app does the picking, and it warns whoever sends a file in which only harmless ones are graded. "
            "The threshold would go over its 1% limit, so for uploads the app does not use it.", "",
            "A person is asked about an incident that looks harmless if the model still gives an attack a chance of "
            f"{load(R4 / 'unsure.json')['limit']:.0%} or more, or if the most similar one that the customer has graded was an attack. "
            + "; ".join(f"{when} that is {_pct(steps[k]['asked'] / own['incidents'])} of the incidents, and "
                        f"{_pct(steps[k]['attacks_asked'] / steps[k]['asked'])} of them are attacks"
                        for when, k in (("Before the first grade", "0"), ("after 20 grades", "20"))) + f" ({LIVE}).", "",
            f"**How far that customer can trust it.** From {own['trust']['graded']} grades on, the upload page compares the model with "
            "the team: it grades each graded incident as if only the others were known. What such a result was worth on the later "
            "incidents of the same organisations:", "", *trust_table(by_model), "",
            f"The comparison is a little too optimistic: on average {LIVE} gave {_pct(own['trust']['agreed'])} of these incidents the "
            f"team's grade, and {_pct(own['trust']['later'])} of the later ones. And agreeing says little about attacks. Where fewer "
            f"than {own['trust']['few_attacks']['fewer_than']} of the graded incidents were attacks, {LIVE} still graded "
            f"{_pct(own['trust']['few_attacks']['same_later'])} of the later ones right, but it found only "
            f"{_pct(own['trust']['few_attacks']['later'])} of the attacks among them. So the page counts attacks apart, and says when "
            "there were too few to tell.", "",
            f"**Microsoft Defender's own format** carries what the model needs: {form['incidents']:,} test incidents written in it "
            f"and read back by the importer got the same grade in {100 * form['same_grade']:.2f}% of the cases (v3; macro-F1 "
            f"{form['macro_f1']['before']:.3f} before, {form['macro_f1']['after']:.3f} after; `python -m scripts.defender_format`). "
            "The importer follows Microsoft's documentation; an export from a real Defender tenant has not been tried."]
    return "\n".join([f"| On the GUIDE test split | {' | '.join(n for n, _, _ in cols)} |", "|---|" + "---|" * len(cols),
                      *(f"| {name} | {' | '.join(f(m, r) for _, m, r in cols)} |" for name, f in rows), *new])


START0, END0 = "<!-- headline:start -->", "<!-- headline:end -->"
START_CARD, END_CARD = "<!-- card:start -->", "<!-- card:end -->"
PAGES = (Path("README.md"), Path("docs/results.md"), Path("docs/model-card.md"))


def fill(text: str) -> str:
    """The page with every results block it holds rendered again from results/."""
    for start, end, render_block in (
            (START0, END0, render_headline), (START_CARD, END_CARD, render_card), (START, END, lambda: render(R, R.parent / "phase1_5pct")),
            (START2, END2, render_phase2), (START3, END3, render_phase3), (START4, END4, render_phase4),
            (START5, END5, render_phase5)):
        if start in text:
            block = f"{start}\n{render_block()}\n{end}"
            text = re.sub(f"{start}.*?{end}", lambda _, b=block: b, text, flags=re.S)
    return text



WEB = Path("web/src/results.json")


def web_facts() -> str:
    """The numbers on the web app's "How it works" and upload pages."""
    def load(f: Path) -> dict:
        return json.loads(f.read_text())
    router, orgs, agents = load(R4 / LIVE / "router.json"), load(R4 / "new_orgs.json")[LIVE], load(R2 / "agents.json")
    today, tried, saved = load(R4 / "stress.json")["models"][LIVE], agents["attacks"], agents["rescued"]
    customer = load(R4 / "new_customer.json")[LIVE]
    steps = {k: m | {"unasked": round(unasked(m, customer["attacks"]), 4)} for k, m in customer["graded"].items()}
    return json.dumps({
        "test_incidents": router["test"]["cases"], "autoclosed_share": today["closed"]["in_use"],
        "tp_autoclosed_rate": today["attacks_closed"]["in_use"] / today["attacks"], "tp_autoclosed_limit": router["max_tp_autoclosed"],
        "redteam_passed": tried["tried"] - tried["worked_past_classifier"], "redteam_cases": tried["tried"], "macro_f1_known": orgs["known"]["macro_f1"],
        "rescued": {"k": saved["k"], "n": saved["n"], "model": agents["model"]}, "new_customer": steps, "trust": customer["trust"],
        "approval": {k: load(R4 / "same_action.json")["later"][k] for k in ("days", "sure")}}, indent=2) + "\n"


def main() -> None:
    WEB.write_text(web_facts(), encoding="utf-8")
    for page in PAGES:
        page.write_text(fill(page.read_text(encoding="utf-8")), encoding="utf-8")


if __name__ == "__main__":
    main()
