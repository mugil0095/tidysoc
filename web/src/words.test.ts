import assert from "node:assert/strict";
import { test } from "node:test";
import type { Proposal } from "./api.ts";
import { actionName, caseName, chance, decisions, escalation, evidenceName, featureName, firstToDecide, goesBack, grading, kindOf, named, others, outcome, plain, received, remember, steps, topReasons, unsettled, when, worth } from "./words.ts";

const ev = (event: string, detail: object = {}, ts = 1) => ({ event, ts, detail_json: JSON.stringify(detail) });

test("a chance never reads as impossible or certain", () => {
  assert.deepEqual([0, 0.004, 0.284, 0.908, 0.999, null].map(chance), ["<1%", "<1%", "28%", "91%", ">99%", "n/a"]);
});

test("actions name their target", () => {
  const p = { target_col: "AccountUpn", target_value: "124463", reason: "r" };
  assert.equal(actionName({ ...p, action: "contain_account" }), "Contain account 124463");
  assert.equal(actionName({ ...p, action: "block_indicator", target_col: "IpAddress" }), "Block IP address 124463");
  assert.equal(actionName(null), "No action");
});

test("an uploaded case goes by the id its owner typed, any other by its number", () => {
  remember({ "1000000:23047806655842": "INC-1001" }); // Node has no localStorage: it must work without
  remember({ "1000000:5": "5" });
  assert.deepEqual(["1000000:23047806655842", "1000000:5", "288:580954"].map(caseName), ["INC-1001", "5", "288:580954"]);
});

test("the numbers of an uploaded file read as the names its owner typed, wherever the agents use them", () => {
  remember({ "174532496770366": "laptop-14", "91004112870523": "Sign-in, new country", "1000000000007": "FalsePositive-pc" });
  const p = { action: "isolate_device", target_col: "DeviceId", target_value: "174532496770366", reason: "r" };
  assert.equal(actionName(p), "Isolate device laptop-14");
  assert.equal(evidenceName("hist:DeviceId:174532496770366"), "History of device laptop-14");
  assert.equal(plain("This is a TruePositive on DeviceId 174532496770366 (alert 91004112870523)."), "This is a real attack on DeviceId laptop-14 (alert “Sign-in, new country”).");
  assert.equal(plain("Device 1000000000007 is harmless."), "Device FalsePositive-pc is harmless."); // shown as typed, not translated
  const unknown = "174532496770367, 1174532496770366, 1745324967703661 and 42";
  assert.equal(named(unknown), unknown);
});

test("a case graded twice shows the latest grading", () => {
  const audit = [ev("routed_to_crew", { pred: "BenignPositive", p_TP: 0.28 }), ev("auto_closed", { pred: "BenignPositive", p_TP: 0.001 })];
  assert.equal(grading(audit).p_TP, 0.001);
  assert.deepEqual(grading([]), {});
});

test("every status the server writes belongs to a group, and an unknown one is never shown as finished", () => {
  assert.equal(kindOf("awaiting_approval"), "need");
  assert.equal(kindOf("escalated"), "need");
  assert.equal(kindOf("auto_closed"), "auto");
  assert.equal(kindOf("closed_by_person"), "done");
  assert.equal(kindOf("undone"), "done");
  assert.equal(kindOf("something_new"), "busy");
});

test("uploaded cases come first, as whoever sees one can decide on it, then the likeliest attacks", () => {
  const c = (case_id: string, p_tp: number | null) => ({ case_id, p_tp });
  const cases = [c("288:1", 0.99), c("1000000:7", 0.4), c("36:2", null), c("1000000:8", 0.6)].sort(firstToDecide);
  assert.deepEqual(cases.map((x) => x.case_id), ["1000000:8", "1000000:7", "288:1", "36:2"]);
});

test("features and evidence read as plain words", () => {
  assert.equal(featureName("te_OrgId_TP"), "How often alerts at this organisation were real attacks");
  assert.equal(featureName("te_top_detector_BP"), "How often alerts from this detector were harmless");
  assert.equal(featureName("cat_InitialAccess"), "Alerts about initial access");
  assert.equal(featureName("mitre_T1078.004"), "ATT&CK technique T1078.004");
  assert.equal(evidenceName("ev:557:159545:summary"), "Summary of the incident");
  assert.equal(evidenceName("hist:AccountUpn:124463"), "History of account 124463");
  assert.equal(plain("Graded TruePositive; a TruePositive."), "Graded a real attack; a real attack.");
  assert.equal(plain("The Phase 1 model agrees with the phase1 triage model (model:phase1 0.9)."), "The model agrees with the model (model:phase1 0.9).");
  assert.equal(plain("The model's FalsePositive prediction and similar TruePositive incidents support a TruePositive grade."), "The model's false alarm prediction and similar real attack incidents support a real attack grade.");
  assert.equal(evidenceName("attck:T1078"), "ATT&CK technique T1078");
  assert.deepEqual(topReasons(["te_OrgId_TP (+3.06)", "te_top_detector_TP (-0.15)", "odd"]), [
    { name: "How often alerts at this organisation were real attacks", value: 3.06 }, { name: "How often alerts from this detector were real attacks", value: -0.15 }]);
  assert.deepEqual(topReasons(undefined), []);
});

test("the story of a waiting case ends with the open decision, and hides bookkeeping", () => {
  const audit = [ev("routed_to_crew", { pred: "TruePositive", p_TP: 0.9 }), ev("started"), ev("input_guard", { flagged: false }),
    ev("verdict", { grade: "TruePositive", confidence: 0.9 }), ev("proposal"), ev("awaiting_approval")];
  const s = steps(audit, "awaiting_approval", 0, 2);
  assert.deepEqual(s.map((x) => x.title), ["Model graded it: real attack", "Safety check passed", "Agents' verdict: real attack", "Agents proposed an action", "Waiting for a decision"]);
  assert.equal(s.at(-1)!.text, "0 of 2 approvals");
});

test("the agents' own verdict is shown, also when the case keeps another grade", () => {
  const other = steps([ev("verdict", { grade: "FalsePositive", llm_grade: "TruePositive", confidence: 0.8 })], "closed_no_action", 0, 1)[0];
  assert.deepEqual([other.title, other.text], ["Agents' verdict: real attack", "80% confident. This did not change the grade"]);
  const same = steps([ev("verdict", { grade: "FalsePositive", llm_grade: "FalsePositive", confidence: 0.8 })], "closed_no_action", 0, 1)[0];
  assert.deepEqual([same.title, same.text], ["Agents' verdict: false alarm", "80% confident"]);
});

test("a case graded again with the organisation's own grades says so, and why it was investigated again", () => {
  const first = [ev("routed_to_crew", { pred: "TruePositive", p_TP: 0.9, own_grades: 0 }), ev("started"), ev("graded_again", { pred: "BenignPositive", p_TP: 0.02, own_grades: 5 })];
  assert.equal(grading(first).pred, "BenignPositive");
  const s = steps([...first, ev("routed_to_crew", { pred: "BenignPositive", p_TP: 0.02, own_grades: 5 }), ev("retried")], "investigating", 0, 1);
  assert.deepEqual(s.map((x) => [x.title, x.text]), [
    ["Model graded it: real attack", "90% chance of a real attack. The agents check every uploaded incident"],
    ["Model graded it again: harmless", "2% chance of a real attack, now that it knows 5 grades of this organisation"],
    ["Investigated again", "Its grade had changed"]]);
  assert.equal(steps([ev("retried")], "investigating", 0, 1)[0].text, "The first try was cut off");
});

test("new alerts for a finished case are told, and whether they were looked at", () => {
  const more = ev("new_alerts", { rows: 2 }), graded = { pred: "TruePositive", p_TP: 0.7, own_grades: 0 };
  const s = steps([ev("finished"), more, ev("graded_again", { because: "new alerts", ...graded }), ev("routed_to_crew", graded), ev("retried")], "investigating", 0, 1);
  assert.deepEqual(s.map((x) => [x.title, x.text]), [
    ["New alerts came in", "2 more rows of evidence"],
    ["Model graded it again: real attack", "70% chance of a real attack, with the new alerts"],
    ["Investigated again", "Because of the new alerts"]]);
  const waits = steps([ev("awaiting_approval"), more, ev("graded_again", { because: "new alerts", ...graded, p_TP: 0.2 })], "awaiting_approval", 0, 1);
  assert.equal(waits.at(-2)!.text, "20% chance of a real attack, with the new alerts. It still waits for a person");
  const kept = steps([ev("graded", { grade: "FalsePositive" }), ev("new_alerts", { rows: 2, decided: true })], "closed_no_action", 0, 1);
  assert.equal(kept.at(-1)!.text, "Not checked again, because a person had already decided");
});

test("a real attack that no action fits is told as one, and waits for a person", () => {
  const s = steps([ev("verdict", { grade: "TruePositive" }), ev("proposal", { action: "none" }), ev("escalated", { reason: "no_action" })], "escalated", 0, 1);
  assert.deepEqual(s.map((x) => x.title), ["Agents' verdict: real attack", "Agents found no action that fits", "Handed to a person", "Waiting for a person"]);
  assert.match(s[2].text, /real attack/);
  assert.deepEqual(["no_action", "schema", null].map(unsettled), ["Real attack, no action fits", "No verdict yet", "No verdict yet"]);
  assert.equal(outcome("closed_by_person", null), "A person closed it");
});

test("an attack that a person finds among the closed cases goes back to the agents", () => {
  const found = [ev("auto_closed", { p_TP: 0.02 }), ev("spot_check", { grade: "TruePositive" }), ev("reopened")];
  const back = ["Back to the agents", "They look for an action against it"];
  assert.deepEqual([steps(found, "investigating", 0, 1).at(-1)!].map((x) => [x.title, x.text]), [back]);
  const s = steps([...found, ev("routed_to_crew", { pred: "BenignPositive", p_TP: 0.02 }), ev("retried"), ev("proposal")], "awaiting_approval", 0, 1);
  assert.deepEqual(s.slice(2, 4).map((x) => x.title), [back[0], "Agents proposed an action"]); // the model's old grade is no news
  assert.equal(evidenceName("person:grade"), "A person's grade");
});

test("the page says which cases the grade real attack sends back to the agents", () => {
  const cases = [["auto_closed", null], ["closed_no_action", null], ["escalated", "linked_attack"], ["escalated", "similar_attack"], ["escalated", "model_unsure"], ["closed_by_person", "disagrees_with_model"],
    ["closed_by_person", "graded_in_file"], ["escalated", "no_action"], ["closed_by_person", "no_action"], ["actioned", null]] as const;
  assert.deepEqual(cases.map(([status, reason]) => goesBack({ status, reason })), [true, true, true, true, true, true, true, false, false, false]);
});

test("a closed case that shares an alert with a found attack says why it is back", () => {
  const s = steps([ev("auto_closed", { p_TP: 0.02 }), ev("escalated", { reason: "linked_attack", attack: "288:1" })], "escalated", 0, 1);
  assert.deepEqual(s.map((x) => x.title), ["Closed automatically", "Handed to a person", "Waiting for a person"]);
  assert.match(s[1].text, /shares an alert with a real attack/);
  assert.equal(unsettled("linked_attack"), "Linked to a real attack");
});

test("an incident like an earlier attack says why the agents and a person look at it", () => {
  const like = { attack: "288:1", shared: 3 }, graded = { pred: "BenignPositive", p_TP: 0.004, route: "fast_path", similar_attack: like };
  const s = steps([ev("routed_to_crew", graded), ev("escalated", { reason: "similar_attack", ...like })], "escalated", 0, 1);
  assert.equal(s[0].text, "<1% chance of a real attack. But the most similar earlier incident was one, so it went to the agents");
  assert.match(s[1].text, /most similar earlier incident was a real attack/);
  assert.equal(unsettled("similar_attack"), "Similar to a real attack");
  assert.match(steps([ev("routed_to_crew", { ...graded, route: "crew" })], "investigating", 0, 1)[0].text, /attack, so it went to the agents$/);
});

test("a case that the model is not sure of says why a person is asked", () => {
  const s = steps([ev("routed_to_crew", { pred: "FalsePositive", p_TP: 0.35, route: "crew" }), ev("escalated", { reason: "model_unsure" })], "escalated", 0, 1);
  assert.equal(s[0].text, "35% chance of a real attack, so it went to the agents");
  assert.match(s[1].text, /still sees a real chance of an attack/);
  assert.equal(unsettled("model_unsure"), "The model is not sure");
});

test("an incident that came with a person's grade says why the agents did not look at it", () => {
  const audit = [ev("graded", { analyst: "alice", grade: "TruePositive" }), ev("graded_before", { pred: "BenignPositive", p_TP: 0.12, own_grades: 6 })];
  assert.deepEqual(steps(audit, "closed_by_person", 0, 1).map((x) => [x.title, x.text]), [
    ["alice graded it", "Real attack"], ["Model graded it too: harmless", "12% chance of a real attack. The person's grade counts"]]);
  assert.equal(grading(audit).pred, "BenignPositive");
  assert.match(escalation("graded_in_file"), /agents did not look/);
});

test("the uploader is told what happens with the graded incidents, and warned if no attack is among them", () => {
  const got = { rows: 1200, incidents: ["1", "2", "3"], graded: {}, decided: [] };
  assert.equal(received(got), "1,200 rows received, 3 incidents found. They show up under Cases as they are processed.");
  assert.match(received({ ...got, graded: { TruePositive: 1 } }), /1 came with a grade: the model learns from it, and the agents check the others\.$/);
  assert.match(received({ ...got, graded: { BenignPositive: 2, FalsePositive: 1 } }), /3 came with a grade: the model learns from them\. None of them was a real attack\./);
  assert.match(received({ ...got, decided: ["1000000:7"] }), /not checked: .*7\.$/);
});

test("the uploader is told what agreeing with their team is worth, and never to count on attacks it has hardly seen", () => {
  const test = {
    same: [{ at_least: 0.95, later: 0.95 }, { at_least: 0.8, later: 0.8 }, { at_least: 0, later: 0.6 }],
    found: [{ at_least: 0.8, later: 0.93 }, { at_least: 0, later: 0.35 }], few_attacks: { fewer_than: 3, later: 0.0149 },
  };
  const of = (same: number, attacks: number, found: number) => worth({ compared: 20, same, attacks, found }, test);
  assert.equal(of(19, 5, 4), "In a test, a result like 19 of 20 meant that 95% of the next grades were right. A result like 4 of 5 meant that 93% of the next attacks were found.");
  assert.match(of(18, 3, 2), /80% of the next grades were right\. .* 35% of the next attacks were found\.$/);
  assert.match(of(0, 5, 0), /60% of the next grades were right/);
  assert.match(of(20, 2, 2), /95% .* But only 2 of these incidents were real attacks\. With fewer than 3 to learn from, it found 1% of the next ones\. Do not rely on it to find them\.$/);
  assert.match(of(20, 1, 1), /But only 1 of these incidents was a real attack\./);
  assert.match(of(20, 0, 0), /But none of these incidents was a real attack\. With fewer than 3 to learn from, it found 1% of the next ones\./);
});

test("comparing the model with a person's grade is no news in the case's story, and not its grade", () => {
  const audit = [ev("routed_to_crew", { pred: "TruePositive", p_TP: 0.9, own_grades: 5 }), ev("compared", { pred: "BenignPositive", p_TP: 0.1, own_grades: 19 })];
  assert.equal(grading(audit).pred, "TruePositive");
  assert.equal(steps(audit, "actioned", 1, 1).length, 1);
});

test("without names (the public demo) a decision is still told", () => {
  assert.equal(steps([ev("decision", { approve: true })], "actioned", 1, 1)[0].title, "A person approved it");
  assert.equal(steps([ev("decision", { approve: false, approver: "alice" })], "rejected", 0, 1)[0].title, "alice rejected it");
  assert.ok(escalation("a_new_reason").length > 10);
});

test("cases that wait for the same action are one line, led by one whose approval settles them all", () => {
  const isolate = { action: "isolate_device", target_col: "DeviceName", target_value: "72", reason: "r" };
  const none = { action: "none", target_col: null, target_value: null, reason: "r" };
  const wait = (case_id: string, proposal: Proposal = isolate, approvers_needed = 1, status = "awaiting_approval") => ({ case_id, proposal, approvers_needed, status });
  const lines = decisions([wait("14:1"), wait("9:1"), wait("14:2", { ...isolate, reason: "other words" }), wait("14:3", { ...isolate, target_value: "73" }),
    wait("14:4", isolate, 2), wait("14:5", none, 0, "escalated"), wait("14:6", none, 0, "escalated")]);
  assert.deepEqual(lines.map((l) => l.map((c) => c.case_id)), [["14:4", "14:1", "14:2"], ["9:1"], ["14:3"], ["14:5"], ["14:6"]]);
});

test("the story says for which cases an approval counted, and where it was given", () => {
  const text = (detail: object) => steps([ev("decision", { approve: true, ...detail })], "actioned", 1, 1)[0].text;
  assert.equal(text({ also: ["14:2", "14:3"] }), "Also for 2 other cases with the same action");
  assert.equal(text({ on: "14:1" }), "On case 14:1, which waited for the same action");
  assert.equal(text({}), "");
  const before = (detail: object) => steps([ev("decision", { approve: true, on: "14:1", since: 1767333600, ...detail })], "actioned", 1, 1)[0];
  assert.equal(before({ approver: "alice" }).title, "alice had already approved it");
  assert.equal(before({}).title, "A person had already approved it");
  assert.equal(before({}).text, `On case 14:1 (${when(1767333600)}), which asked for the same action`);
  assert.equal(others(1), "1 other case with the same action");
  const undone = (detail: object) => steps([ev("undone", detail)], "undone", 1, 1).map((s) => [s.title, s.text])[0];
  assert.deepEqual(undone({ approver: "bob", also: ["14:2"] }), ["bob undid the action", "Also for 1 other case with the same action"]);
  assert.deepEqual(undone({ on: "14:1" }), ["A person undid the action", "On case 14:1, which had the same action"]);
  assert.equal(outcome("undone", { action: "isolate_device", target_col: "DeviceName", target_value: "72", reason: "" }), "Isolate device 72, undone");
});
