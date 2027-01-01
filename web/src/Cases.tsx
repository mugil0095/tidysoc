import { type CSSProperties, useMemo, useState } from "react";
import type { CaseRow } from "./api.ts";
import { Loaded, useData } from "./ui.tsx";
import { actionName, caseName, chance, decisions, escalation, firstToDecide, gradeName, type Kind, kindOf, outcome, plain, unsettled } from "./words.ts";

const ON_WALL = 800; // the latest ones; the table below has them all
const PAGE = 25;
const GROUPS: [Kind, string][] = [
  ["auto", "closed automatically"], ["agents", "closed after agents checked"], ["done", "decided by a person"], ["busy", "being investigated"], ["need", "waiting"],
];

const headline = (c: CaseRow) => (c.status === "escalated" ? unsettled(c.reason) : actionName(c.proposal));

function Wall({ cases, picked, pick }: { cases: CaseRow[]; picked?: CaseRow; pick: (c: CaseRow) => void }) {
  const shown = cases.slice(-ON_WALL);
  const columns = Math.max(20, Math.ceil(Math.sqrt(shown.length * 2)));
  // the same cases are in the lists as text, so the wall is left out for screen readers and the keyboard
  return (
    <div className="wall" style={{ "--columns": columns } as CSSProperties} aria-hidden="true">
      {shown.map((c, i) => (
        <button key={c.case_id} tabIndex={-1} title={`${caseName(c.case_id)}: ${outcome(c.status, c.proposal)}`} onClick={() => pick(c)}
          className={`${kindOf(c.status)}${c === picked ? " picked" : ""}`} style={{ animationDelay: `${Math.round((i / shown.length) * 900)}ms` }} />
      ))}
    </div>
  );
}

function Peek({ c }: { c: CaseRow }) {
  const need = kindOf(c.status) === "need";
  return (
    <aside className="panel">
      <span className="mono">{caseName(c.case_id)}</span>
      <h2>{need ? headline(c) : outcome(c.status, c.proposal)}</h2>
      <div className="big"><b>{chance(c.p_tp)}</b><span>chance of a real attack,<br />says the model</span></div>
      <div className="gauge"><i style={{ width: `${100 * (c.p_tp ?? 0)}%` }} /></div>
      <p>{c.status === "escalated" ? escalation(c.reason) : c.summary ? plain(c.summary) : `The model graded it “${gradeName(c.grade).toLowerCase()}”. The agents wrote nothing about it.`}</p>
      <a className="btn main wide" href={`#/case/${c.case_id}`}>Open the case</a>
    </aside>
  );
}

export function Cases() {
  const { data, error, reload } = useData<CaseRow[]>("/cases");
  const [pickedId, pick] = useState<string>();
  const [tab, setTab] = useState<Kind | "all">("all");
  const [find, setFind] = useState("");
  const [shown, setShown] = useState(PAGE);
  const cases = useMemo(() => data ?? [], [data]);
  const waiting = useMemo(() => cases.filter((c) => kindOf(c.status) === "need").sort(firstToDecide), [cases]);
  const lines = useMemo(() => decisions(waiting), [waiting]);
  const picked = cases.find((c) => c.case_id === pickedId) ?? waiting[0] ?? cases.at(-1);
  const count = (k: Kind) => cases.filter((c) => kindOf(c.status) === k).length;
  const groups = GROUPS.filter(([k]) => count(k));
  const rows = cases.filter((c) => (tab === "all" || kindOf(c.status) === tab) && `${c.case_id} ${caseName(c.case_id)}`.toLowerCase().includes(find.trim().toLowerCase())).reverse();

  return (
    <Loaded error={error} ready={!!data} reload={reload}>
      {cases.length === 0 ? (
        <section className="empty"><h1>No alerts yet</h1><p>Cases show up here as soon as alerts come in. You can <a href="#/upload">upload your own</a>.</p></section>
      ) : (
        <>
          <div className="night">
            <section>
              <h1>
                {cases.length.toLocaleString()} {cases.length === 1 ? "alert" : "alerts"} came in.<br />
                <span className={waiting.length ? "amber" : "calm"}>{waiting.length ? `${waiting.length} ${waiting.length === 1 ? "needs" : "need"} a person.` : "Nothing needs a person."}</span>
              </h1>
              <Wall cases={cases} picked={picked} pick={(c) => pick(c.case_id)} />
              <ul className="key">{groups.map(([k, text]) => <li key={k}><i className={k} /><b>{count(k)}</b> {text}</li>)}</ul>
            </section>
            {picked && <Peek c={picked} />}
          </div>

          {waiting.length > 0 && (
            <section className="part">
              <h2>Waiting for a person</h2>
              {lines.length < waiting.length && <p className="soft">Cases that wait for the same action share a line. One approval settles them all.</p>}
              <ul className="tasks">{lines.map(([c, ...more]) => (
                <li key={c.case_id}><a href={`#/case/${c.case_id}`}>
                  <i /><span><b>{headline(c)}</b><span className="mono">{caseName(c.case_id)}{more.length > 0 && ` and ${more.length} more`}</span></span><em>{chance(c.p_tp)}</em>
                </a></li>
              ))}</ul>
            </section>
          )}

          <section className="part">
            <div className="bar">
              <h2>All cases</h2>
              <input type="search" aria-label="Find a case by its number" placeholder="Find a case number" value={find} onChange={(e) => { setFind(e.target.value); setShown(PAGE); }} />
              <button className="btn" onClick={reload}>Refresh</button>
            </div>
            <div className="tabs" role="group" aria-label="Show">
              <button aria-pressed={tab === "all"} onClick={() => { setTab("all"); setShown(PAGE); }}>All {cases.length.toLocaleString()}</button>
              {groups.map(([k, text]) => (
                <button key={k} aria-pressed={tab === k} onClick={() => { setTab(k); setShown(PAGE); }}>{text[0].toUpperCase() + text.slice(1)} {count(k)}</button>
              ))}
            </div>
            {rows.length ? (
              <div className="scroll"><table>
                <thead><tr><th>Case</th><th>Model’s grade</th><th>Chance of a real attack</th><th>What happened</th></tr></thead>
                <tbody>{rows.slice(0, shown).map((c) => (
                  <tr key={c.case_id}>
                    <td><a className="mono" href={`#/case/${c.case_id}`}>{caseName(c.case_id)}</a></td>
                    <td>{gradeName(c.grade)}</td>
                    <td><span className="p"><b>{chance(c.p_tp)}</b><u><i style={{ width: `${100 * (c.p_tp ?? 0)}%` }} /></u></span></td>
                    <td>{outcome(c.status, c.proposal)}</td>
                  </tr>
                ))}</tbody>
              </table></div>
            ) : <p className="soft">No case matches.</p>}
            {rows.length > shown && <button className="btn more" onClick={() => setShown(shown + 4 * PAGE)}>Show more ({(rows.length - shown).toLocaleString()} left)</button>}
          </section>
        </>
      )}
    </Loaded>
  );
}
