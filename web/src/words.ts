// Turns what the server stores into words a person can read. No React here, so `npm test` can check it.
import type { AuditEvent, CaseRow, Grade, Proposal } from "./api.ts";

// What this person typed in their files: incident ids by case id, all other names by number. The server has only numbers
// for them, so this browser keeps them until the sign-out; where it may not, they are known until the page is closed.
// shortcut: a browser keeps 5 MB, about 100 full files; drop the oldest once somebody gets there
const TYPED = "tidysoc-typed-ids";
let typed: Record<string, string> = {};
try { typed = JSON.parse(localStorage.getItem(TYPED) ?? "{}"); } catch { /* see above */ }
export function remember(more: Record<string, string>) {
  typed = { ...typed, ...more };
  try { localStorage.setItem(TYPED, JSON.stringify(typed)); } catch { /* see above */ }
}

/** The text with those names in place of their numbers, which have 13 digits or more: _pseudonym() in ingest.py. A name of
 * several words gets quotes: it may come from an attacker, and must not read like a part of the sentence. */
export const named = (text: string) => text.replace(/\d{13,}/g, (n) => {
  const name = typed[n] ?? n;
  return /\s/.test(name) ? `“${name}”` : name;
});

/** What a person knows a case by: the id they typed, else its number. */
export const caseName = (id: string) => typed[id] ?? id;

export const GRADES = { TruePositive: "Real attack", BenignPositive: "Harmless", FalsePositive: "False alarm" } as const;

export const gradeName = (g: string | null | undefined) => (g && g in GRADES ? GRADES[g as keyof typeof GRADES] : "No grade");

export function chance(p: number | null | undefined): string {
  if (p == null) return "n/a";
  return p < 0.01 ? "<1%" : p > 0.99 ? ">99%" : `${Math.round(p * 100)}%`;
}

export const percent = (p: number | null | undefined, digits = 0) => (p == null ? "n/a" : `${(100 * p).toFixed(digits)}%`);

/** "InitialAccess" -> "initial access"; codes such as "OAuthApplication" keep their capitals. */
const spaced = (s: string) => s.replace(/([a-z])([A-Z])/g, "$1 $2").replace(/\b([A-Z])([a-z]+)\b/g, (_, a, b) => a.toLowerCase() + b);

const TARGETS: Record<string, string> = { IpAddress: "IP address", Url: "link", Sha256: "file hash", FileName: "file" };

export function actionName(p: Proposal | null): string {
  if (!p || p.action === "none") return "No action";
  const target = named(p.target_value ?? "");
  if (p.action === "contain_account") return `Contain account ${target}`;
  if (p.action === "isolate_device") return `Isolate device ${target}`;
  if (p.action === "block_indicator") return `Block ${TARGETS[p.target_col ?? ""] ?? p.target_col} ${target}`;
  return `${spaced(p.action.replaceAll("_", " "))} ${target}`.trim();
}

const REASONS: Record<string, string> = {
  budget: "The agents used up their budget for this case before they finished.",
  llm_unavailable: "The agents' language model was not available. They will try again by themselves.",
  llm_error: "The agents' language model returned an error.",
  schema: "The agents' answer was not usable, twice.",
  citations: "The agents cited evidence that is not in this case.",
  policy: "The agents proposed an action that is not allowed for this target.",
  disagrees_with_model: "The agents are confident that the model's grade is wrong.",
  no_action: "This looks like a real attack, but none of the actions the agents can propose fits it.",
  linked_attack: "It was closed as harmless, but it shares an alert with a real attack that people found.",
  similar_attack: "The model grades it as harmless, but the most similar earlier incident was a real attack.",
  model_unsure: "The model grades it as harmless, but still sees a real chance of an attack.",
  graded_in_file: "It came with a person's grade, so the agents did not look at it. The model learns from it.",
  worker_error: "Something went wrong while this case was processed.",
  "input_guard:injection": "The alert contains text that looks like hidden instructions for the agents.",
  "input_guard:guard_unavailable": "The safety check was not available.",
};
export const escalation = (reason: string | null | undefined) => REASONS[reason ?? ""] ?? "The agents handed this case over.";
/** The headline of a case that was handed over. */
export const unsettled = (reason: string | null | undefined) =>
  ({ no_action: "Real attack, no action fits", linked_attack: "Linked to a real attack", similar_attack: "Similar to a real attack", model_unsure: "The model is not sure" }[reason ?? ""] ?? "No verdict yet");

/** Whether the grade "real attack" sends the case back to the agents: reopen() in crew/store.py. */
export const goesBack = (c: { status: string; reason: string | null }) => ["auto_closed", "closed_no_action"].includes(c.status)
  || (["escalated", "closed_by_person"].includes(c.status) && ["linked_attack", "similar_attack", "model_unsure", "disagrees_with_model", "graded_in_file"].includes(c.reason ?? ""));

/** The agents use the grades' technical names in their text, and the model's internal one ("the Phase 1 model"). */
export const plain = (text: string) =>
  named(text.replace(/\b(?:a )?True ?Positive\b/g, "a real attack").replace(/\b(?:a )?Benign ?Positive\b/g, "harmless").replace(/\b(?:a )?False ?Positive\b/g, "a false alarm")
    .replace(/(\b(?:the|this|these|high|high-confidence|multiple|similar|past|prior|previous|historical)|'s) a (?=real attack|false alarm)/gi, "$1 ")
    .replace(/(?<!:)\bphase ?1 (?:triage |machine learning )?/gi, ""));

/** Somebody's own alerts: only they and the admins get to see the case, and they decide on it. */
export const uploaded = (c: { case_id: string }) => Number(c.case_id.split(":")[0]) >= 1_000_000;

type Waiting = Pick<CaseRow, "case_id" | "p_tp">;
/** Sorts what waits for a person: uploaded cases first, then the likeliest attacks. */
export const firstToDecide = (a: Waiting, b: Waiting) => Number(uploaded(b)) - Number(uploaded(a)) || (b.p_tp ?? 0) - (a.p_tp ?? 0);

/** What waits for a person, a line for each decision: cases that wait for the same action on the same thing share one. It
 * leads to the one that needs the most people, whose approval settles the others: same_action() in crew/graph.py. */
export function decisions<T extends Pick<CaseRow, "case_id" | "status" | "proposal" | "approvers_needed">>(waiting: T[]): T[][] {
  const lines = new Map<string, T[]>();
  for (const c of waiting) {
    const p = c.status === "escalated" ? null : c.proposal;
    const line = p ? JSON.stringify([c.case_id.split(":")[0], p.action, p.target_col, p.target_value]) : c.case_id;
    lines.set(line, [...(lines.get(line) ?? []), c]);
  }
  return [...lines.values()].map((l) => l.sort((a, b) => (b.approvers_needed ?? 0) - (a.approvers_needed ?? 0)));
}

export const others = (n: number) => `${n} other ${n === 1 ? "case" : "cases"} with the same action`;

/** Which of the four groups on the wall a case belongs to. */
export type Kind = "auto" | "agents" | "done" | "need" | "busy";
const KINDS: Record<string, Kind> = {
  auto_closed: "auto", closed_no_action: "agents", actioned: "done", undone: "done", rejected: "done", closed_by_person: "done",
  awaiting_approval: "need", escalated: "need", deciding: "need", investigating: "busy",
};
export const kindOf = (status: string): Kind => KINDS[status] ?? "busy";

export const outcome = (status: string, p: Proposal | null): string => ({
  auto_closed: "Closed automatically", closed_no_action: "Agents checked, no action", rejected: "A person rejected the action", closed_by_person: "A person closed it",
  actioned: `${actionName(p)}, approved`, undone: `${actionName(p)}, undone`, awaiting_approval: "Waiting for a decision", escalated: "Waiting for a person",
  deciding: "A decision is being recorded", investigating: "Agents are working on it",
}[status] ?? status);

export function evidenceName(id: string): string {
  const parts = id.split("|")[0].trim().split(":");
  if (parts[0] === "model") return "The model's grade";
  if (parts[0] === "person") return "A person's grade";
  if (parts[0] === "ev") return parts[3] === "summary" ? "Summary of the incident" : `Alert evidence ${parts[3] ?? ""}`.trim();
  if (parts[0] === "hist") return `History of ${/Account/.test(parts[1]) ? "account" : /Device/.test(parts[1]) ? "device" : TARGETS[parts[1]] ?? parts[1]} ${named(parts.slice(2).join(":"))}`;
  if (parts[0] === "sim") return "Similar past incidents";
  if (parts[0] === "attck") return `ATT&CK technique ${parts.slice(1).join(":")}`;
  return "Other evidence";
}

const COUNTS: Record<string, string> = {
  n_evidence: "Amount of evidence", n_alerts: "Number of alerts", n_entity_types: "Kinds of evidence",
  n_detectors: "Number of detectors", duration_min: "How long it lasted",
};
const HISTORY: Record<string, string> = { TP: "real attacks", BP: "harmless", FP: "false alarms" };

export function featureName(f: string): string {
  if (f in COUNTS) return COUNTS[f];
  const te = /^te_(OrgId|top_detector)_(TP|BP|FP)$/.exec(f);
  if (te) return `How often alerts ${te[1] === "OrgId" ? "at this organisation" : "from this detector"} were ${HISTORY[te[2]]}`;
  const [, kind, rest] = /^([a-z]+)_(.+)$/.exec(f) ?? [null, "", f];
  if (rest === "other") return "Uncommon values";
  if (kind === "cat") return `Alerts about ${spaced(rest)}`;
  if (kind === "ent") return `Evidence about ${spaced(rest)}`;
  if (kind === "mitre") return `ATT&CK technique ${rest}`;
  if (kind === "sus" || kind === "ver") return `Marked ${spaced(rest)} by a security tool`;
  return f;
}

export function topReasons(raw: unknown): { name: string; value: number }[] {
  if (!Array.isArray(raw)) return [];
  return raw.flatMap((r) => {
    const m = /^(\S+) \(([+-]?[\d.]+)\)$/.exec(String(r));
    return m ? [{ name: featureName(m[1]), value: Number(m[2]) }] : [];
  });
}

type Detail = Record<string, unknown>;
export const detailOf = (e: AuditEvent): Detail => {
  try {
    return JSON.parse(e.detail_json ?? "{}") ?? {};
  } catch {
    return {};
  }
};

export interface Received { rows: number; incidents: string[]; graded: Partial<Record<Grade, number>>; decided: string[] }

/** What the uploader is told about their file. */
export function received(got: Received): string {
  const found = got.incidents.length, graded = Object.values(got.graded).reduce((a, b) => a + b, 0);
  return [
    `${got.rows.toLocaleString()} rows received, ${found} ${found === 1 ? "incident" : "incidents"} found. They show up under Cases as they are processed.`,
    graded && `${graded} came with a grade: the model learns from ${graded === 1 ? "it" : "them"}${graded < found ? ", and the agents check the others" : ""}.`,
    graded && !got.graded.TruePositive && "None of them was a real attack. If your team has found any, upload those too: from harmless ones alone the model learns to miss attacks.",
    got.decided.length && `A person has already decided these, so their new alerts are not checked: ${got.decided.map(caseName).join(", ")}.`,
  ].filter(Boolean).join(" ");
}

/** How the model's grades compare with the uploader's own: agreement() in crew/store.py. */
export interface Agreement { compared: number; same: number; attacks: number; found: number }
type Groups = { at_least: number; later: number }[];

/** What such a result was worth at the organisations of the test: trust() in scripts/new_customer.py. */
export function worth(a: Agreement, test: { same: Groups; found: Groups; few_attacks: { fewer_than: number; later: number } }): string {
  const later = (groups: Groups, share: number) => percent(groups.find((g) => share >= g.at_least)!.later);
  const right = `In a test, a result like ${a.same} of ${a.compared} meant that ${later(test.same, a.same / a.compared)} of the next grades were right.`;
  if (a.attacks >= test.few_attacks.fewer_than) return `${right} A result like ${a.found} of ${a.attacks} meant that ${later(test.found, a.found / a.attacks)} of the next attacks were found.`;
  return `${right} But ${a.attacks ? `only ${a.attacks}` : "none"} of these incidents ${a.attacks > 1 ? "were real attacks" : "was a real attack"}. With fewer than ${test.few_attacks.fewer_than} to learn from, it found ${percent(test.few_attacks.later)} of the next ones. Do not rely on it to find them.`;
}

/** The model's latest grading: a case can be graded again, after an outage or with its organisation's own grades. The
 * events are GRADINGS in crew/store.py. */
export function grading(audit: AuditEvent[]): { pred?: string; p_TP?: number; top_features?: unknown } {
  const last = audit.filter((e) => ["routed_to_crew", "auto_closed", "graded_again", "graded_before"].includes(e.event)).at(-1);
  return last ? detailOf(last) : {};
}

export type Step = { title: string; text: string; ts: number | null; now?: boolean };

export function steps(audit: AuditEvent[], status: string, approvals: number, needed: number): Step[] {
  const out: Step[] = audit.flatMap((e, i) => {
    const d = detailOf(e);
    const who = (name: unknown) => (typeof name === "string" ? name : "A person");
    const step = (title: string, text = ""): Step[] => [{ title, text, ts: e.ts }];
    switch (e.event) {
      case "routed_to_crew": return ["graded_again", "reopened"].includes(audit[i - 1]?.event) ? []
        : step(`Model graded it: ${gradeName(d.pred as string).toLowerCase()}`, `${chance(d.p_TP as number)} chance of a real attack${d.own_grades != null ? ". The agents check every uploaded incident" : d.similar_attack && d.route === "fast_path" ? ". But the most similar earlier incident was one, so it went to the agents" : ", so it went to the agents"}`);
      case "graded_again": return step(`Model graded it again: ${gradeName(d.pred as string).toLowerCase()}`, `${chance(d.p_TP as number)} chance of a real attack, ${d.because === "new alerts" ? `with the new alerts${audit[i + 1]?.event === "routed_to_crew" ? "" : ". It still waits for a person"}` : `now that it knows ${d.own_grades} grades of this organisation`}`);
      case "graded_before": return step(`Model graded it too: ${gradeName(d.pred as string).toLowerCase()}`, `${chance(d.p_TP as number)} chance of a real attack. The person's grade counts`);
      case "new_alerts": return step("New alerts came in", d.decided ? "Not checked again, because a person had already decided" : `${d.rows} more ${d.rows === 1 ? "row" : "rows"} of evidence`);
      case "auto_closed": return step("Closed automatically", `${chance(d.p_TP as number)} chance of a real attack`);
      case "reopened": return step("Back to the agents", "They look for an action against it");
      case "retried": return audit[i - 2]?.event === "reopened" ? [] : step("Investigated again", audit[i - 2]?.event !== "graded_again" ? "The first try was cut off" : detailOf(audit[i - 2]).because === "new alerts" ? "Because of the new alerts" : "Its grade had changed");
      case "input_guard": return d.flagged ? step("Safety check stopped it", "Possible hidden instructions in the alert") : step("Safety check passed", "No hidden instructions found");
      case "investigated": return step("Agents gathered evidence", d.evidence_items ? `${d.evidence_items} pieces` : "");
      case "verdict": { // `grade` is the one the case keeps
        const own = (d.llm_grade ?? d.grade) as string;
        return step(`Agents' verdict: ${gradeName(own).toLowerCase()}`, [d.confidence != null && `${percent(d.confidence as number)} confident`, own !== d.grade && "This did not change the grade"].filter(Boolean).join(". "));
      }
      case "proposal": return step(d.action === "none" ? "Agents found no action that fits" : "Agents proposed an action");
      case "escalated": return step("Handed to a person", escalation(d.reason as string));
      case "decision": return d.since // it came in later: approved_before() in worker.py
        ? step(`${who(d.approver)} had already approved it`, `On case ${caseName(d.on as string)} (${when(d.since as number)}), which asked for the same action`)
        : step(`${who(d.approver)} ${d.approve ? "approved" : "rejected"} it`,
        d.on ? `On case ${caseName(d.on as string)}, which waited for the same action` : Array.isArray(d.also) ? `Also for ${others(d.also.length)}` : "");
      case "decision_ignored":
      case "decision_not_counted": return step("A decision did not count");
      case "action_simulated": return step("Action done", "Simulated: no real system was touched");
      case "undone": return step(`${who(d.approver)} undid the action`, d.on ? `On case ${caseName(d.on as string)}, which had the same action` : Array.isArray(d.also) ? `Also for ${others(d.also.length)}` : "");
      case "graded": return step(`${who(d.analyst)} graded it`, gradeName(d.grade as string));
      case "spot_check": return step(`${who(d.analyst)} spot-checked it`, gradeName(d.grade as string));
      default: return []; // bookkeeping: started, awaiting_approval, finished, rerun_refused
    }
  });
  if (status === "awaiting_approval") out.push({ title: "Waiting for a decision", text: `${approvals} of ${needed} approval${needed > 1 ? "s" : ""}`, ts: null, now: true });
  if (status === "escalated") out.push({ title: "Waiting for a person", text: "", ts: null, now: true });
  return out;
}

export const when = (ts: number) => new Date(ts * 1000).toLocaleString(undefined, { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });
