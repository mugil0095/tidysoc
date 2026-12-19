import assert from "node:assert/strict";
import { test } from "node:test";
import { actionName, chance, escalation, evidenceName, featureName, grading, kindOf, plain, steps, topReasons } from "./words.ts";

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

test("a case graded twice shows the latest grading", () => {
  const audit = [ev("routed_to_crew", { pred: "BenignPositive", p_TP: 0.28 }), ev("auto_closed", { pred: "BenignPositive", p_TP: 0.001 })];
  assert.equal(grading(audit).p_TP, 0.001);
  assert.deepEqual(grading([]), {});
});

test("every status the server writes belongs to a group, and an unknown one is never shown as finished", () => {
  assert.equal(kindOf("awaiting_approval"), "need");
  assert.equal(kindOf("escalated"), "need");
  assert.equal(kindOf("auto_closed"), "auto");
  assert.equal(kindOf("something_new"), "busy");
});

test("features and evidence read as plain words", () => {
  assert.equal(featureName("te_OrgId_TP"), "Past real attacks at this organisation");
  assert.equal(featureName("te_top_detector_BP"), "Past harmless alerts from this detector");
  assert.equal(featureName("cat_InitialAccess"), "Alerts about initial access");
  assert.equal(featureName("mitre_T1078.004"), "ATT&CK technique T1078.004");
  assert.equal(evidenceName("ev:557:159545:summary"), "Summary of the incident");
  assert.equal(evidenceName("hist:AccountUpn:124463"), "History of account 124463");
  assert.equal(plain("Graded TruePositive; a TruePositive."), "Graded a real attack; a real attack.");
  assert.equal(evidenceName("attck:T1078"), "ATT&CK technique T1078");
  assert.deepEqual(topReasons(["te_OrgId_TP (+3.06)", "te_top_detector_TP (-0.15)", "odd"]), [
    { name: "Past real attacks at this organisation", value: 3.06 }, { name: "Past real attacks from this detector", value: -0.15 }]);
  assert.deepEqual(topReasons(undefined), []);
});

test("the story of a waiting case ends with the open decision, and hides bookkeeping", () => {
  const audit = [ev("routed_to_crew", { pred: "TruePositive", p_TP: 0.9 }), ev("started"), ev("input_guard", { flagged: false }),
    ev("verdict", { grade: "TruePositive", confidence: 0.9 }), ev("proposal"), ev("awaiting_approval")];
  const s = steps(audit, "awaiting_approval", 0, 2);
  assert.deepEqual(s.map((x) => x.title), ["Model graded it: real attack", "Safety check passed", "Agents' verdict: real attack", "Agents proposed an action", "Waiting for a decision"]);
  assert.equal(s.at(-1)!.text, "0 of 2 approvals");
});

test("without names (the public demo) a decision is still told", () => {
  assert.equal(steps([ev("decision", { approve: true })], "actioned", 1, 1)[0].title, "A person approved it");
  assert.equal(steps([ev("decision", { approve: false, approver: "alice" })], "rejected", 0, 1)[0].title, "alice rejected it");
  assert.ok(escalation("a_new_reason").length > 10);
});
