import { Fragment, useState } from "react";
import { ApiError, atLeast, call, type CaseDetail, type Grade, type Session } from "./api.ts";
import r from "./results.json"; // written by scripts/write_results.py from results/
import { Loaded, useAction, useData } from "./ui.tsx";
import { actionName, caseName, chance, detailOf, escalation, evidenceName, goesBack, GRADES, gradeName, grading, kindOf, named, others, outcome, percent, plain, steps, topReasons, unsettled, uploaded, when } from "./words.ts";

export function GradeForm({ path, button, done }: { path: string; button: string; done: () => void }) {
  const [grade, setGrade] = useState<Grade | "">("");
  const { busy, run, message } = useAction();
  const save = () => run(async () => {
    if (!grade) throw new Error("Choose a grade first.");
    await call(path, { grade });
    done();
    return `Saved as “${GRADES[grade].toLowerCase()}”. Thank you.`;
  });
  return (
    <>
      <div className="grade">
        <label>Correct grade
          <select value={grade} onChange={(e) => setGrade(e.target.value as Grade)}>
            <option value="" disabled>Choose…</option>
            {Object.entries(GRADES).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
          </select>
        </label>
        <button className="btn" disabled={busy} onClick={save}>{button}</button>
      </div>
      {message}
    </>
  );
}

/** For uploaded cases in a browser that did not send the file, or forgot it when its person signed out. */
export const NameHint = ({ cases }: { cases: string[] }) => cases.some((id) => caseName(id) === id)
  && <p>Numbers instead of names? Only the browser that uploaded the file knows them. Upload it again to see them here. Nothing is counted twice.</p>;

function Decision({ c, session, reload }: { c: CaseDetail; session: Session; reload: () => void }) {
  const { busy, run, message } = useAction();
  const needed = c.approvers_needed || 1;
  const yes = c.approvals.filter((a) => a.decision === "approve").length;
  const open = c.status === "awaiting_approval";
  const same = Object.keys(c.same_action);
  const decided = c.approvals.some((a) => a.approver && a.approver === session.name?.toLowerCase()); // names are stored in lower case
  const allowed = atLeast(session.role, uploaded(c) ? "uploader" : "approver");
  const may = allowed && !decided;
  const links = (ids: string[]) => ids.map((id, i) => <Fragment key={id}>{i > 0 && ", "}<a href={`#/case/${id}`}>{caseName(id)}</a></Fragment>);

  // sends the id of the proposal on screen: the server refuses it if the case has changed since
  const decide = (approve: boolean) => run(async () => {
    try {
      const r = await call<{ status: string; also?: number }>(`/cases/${c.case_id}/decision`, { approve, proposal_id: c.proposal_id, same_action: c.same_action });
      if (r.status === "awaiting_approval") return "Your approval is recorded.";
      if (r.status === "rejected") return "Rejected. Nothing was done.";
      return `Approved. The action was simulated.${r.also ? ` ${others(r.also)} ${r.also === 1 ? "is" : "are"} being settled now.` : ""}`;
    } catch (e) {
      if (!(e instanceof ApiError) || e.status !== 0) throw e;
      throw new Error("No answer, so your decision may or may not have been recorded. Decide again: that is safe, nobody is counted twice.");
    } finally {
      reload(); // whatever happened, show the case as it is now
    }
  });

  const undo = () => run(async () => {
    try {
      const r = await call<{ also: number }>(`/cases/${c.case_id}/undo`, {});
      return `Undone${r.also ? `, also in ${others(r.also)}` : ""}. This was simulated too.`;
    } finally {
      reload();
    }
  });

  if (c.status === "escalated") {
    const mayClose = atLeast(session.role, uploaded(c) ? "uploader" : "analyst");
    const other = c.audit.map(detailOf).filter((d) => d.attack).at(-1) as { attack: string; shared?: number; case?: boolean } | undefined;
    return (
      <section className="panel act">
        <span className="flag"><i />Needs a person</span>
        <h2>{unsettled(c.reason)}</h2>
        <p>{escalation(c.reason)}</p>
        {c.reason === "no_action" && c.proposal && <p>{plain(c.proposal.reason)}</p>}
        {c.reason === "linked_attack" && other && <p><a href={`#/case/${other.attack}`}>Open that attack, case {caseName(other.attack)}</a></p>}
        {c.reason === "similar_attack" && other && <p>It shares {other.shared} identifiers (accounts, devices, addresses, files) with {other.case || uploaded(c) ? <a href={`#/case/${other.attack}`}>case {caseName(other.attack)}</a> : `incident ${other.attack} from this organisation’s history`}.</p>}
        {goesBack(c) && mayClose && <p>If it is a real attack, the agents look for an action. Any other grade closes the case.</p>}
        {c.reason !== "llm_unavailable" && (mayClose
          ? <GradeForm path={`/cases/${c.case_id}/grade`} button={goesBack(c) ? "Save" : "Close the case"} done={reload} />
          : <p className="fine">{session.name ? "Your role cannot close it. An analyst can." : "Analysts can close it after signing in."}</p>)}
      </section>
    );
  }
  return (
    <section className={open ? "panel act" : "panel"}>
      {open && <span className="flag"><i />{may ? "Needs your decision" : "Needs a decision"}</span>}
      <h2>{open ? actionName(c.proposal) : outcome(c.status, c.proposal)}</h2>
      {c.proposal && <p>{plain(c.proposal.reason)}</p>}
      {same.length > 0 && (
        <details>
          <summary>{needed > 1 ? "The last approval" : "Approving"} also settles <b>{others(same.length)}</b></summary>
          <p className="fine">{links(same)}. Rejecting counts only for this case.</p>
        </details>
      )}
      {open && may && (
        <div className="two">
          <button className="btn main" disabled={busy} onClick={() => decide(true)}>Approve</button>
          <button className="btn" disabled={busy} onClick={() => decide(false)}>Reject</button>
        </div>
      )}
      {c.status === "actioned" && (allowed ? (
        <details onToggle={(e) => e.currentTarget.open && reload() /* right after an approval the others are still being settled */}>
          <summary>Undo it</summary>
          <p>This frees {actionName(c.proposal).replace(/^\S+ /, "")} again{c.stands_in.length > 0 && <>, also in <b>{others(c.stands_in.length)}</b> ({links(c.stands_in)})</>}. After that, the action cannot be approved again for {c.stands_in.length > 0 ? "these cases" : "this case"}.</p>
          <button className="btn" disabled={busy} onClick={undo}>Undo the action</button>
        </details>
      ) : <p className="fine">{session.name ? "An approver can undo this." : "Approvers can undo this after signing in."}</p>)}
      {message}
      {open && (
        <p className="fine">
          {needed > 1 ? `${needed} people have to approve, because this would affect many others. ${yes} of ${needed} so far.` : "One approval is enough."} An approval also counts for new cases with the same action in the next {r.approval.days} days, if {uploaded(c) ? "a person has graded them as real attacks" : `the model is at least ${percent(r.approval.sure)} sure of an attack`} and no other device or account is involved. This is a simulation: no real system is touched.
        </p>
      )}
      {open && !may && <p className="fine">{decided ? `You have approved this. ${uploaded(c) && session.role !== "admin" ? "An admin" : "Someone else"} has to decide too.` : session.name ? `Your role cannot decide. An ${uploaded(c) ? "admin" : "approver"} can.` : "Approvers can decide after signing in."}</p>}
    </section>
  );
}

function Body({ c, session, reload }: { c: CaseDetail; session: Session; reload: () => void }) {
  const model = grading(c.audit);
  const reasons = topReasons(model.top_features);
  const most = Math.max(...reasons.map((r) => Math.abs(r.value)), 0.01);
  const v = c.verdict;
  const story = steps(c.audit, c.status, c.approvals.filter((a) => a.decision === "approve").length, c.approvers_needed || 1);
  const label = c.labels.at(-1);
  const unanswered = c.status === "undone" && !label;
  const target = c.proposal && c.proposal.action !== "none" ? ` on ${actionName(c.proposal).replace(/^\S+ /, "")}` : "";
  const lead = v?.summary ? plain(v.summary)
    : ["escalated", "closed_by_person"].includes(c.status) ? escalation(c.reason)
    : kindOf(c.status) === "busy" ? "The agents are still working on this case."
    : `The model gives this a ${chance(model.p_TP)} chance of being a real attack, low enough to close it without a person.`;
  return (
    <div className="case">
      <div>
        <h1>{gradeName(v?.grade ?? (c.reason === "graded_in_file" ? label?.grade : model.pred))}{target}</h1>
        <p className="soft">Case <span className="mono">{caseName(c.case_id)}</span> from organisation {c.case_id.split(":")[0]}</p>
        {uploaded(c) && <NameHint cases={[c.case_id]} />}
        <p className="lead">{lead}</p>
        {v?.summary && <p className="soft">Written by the agents{v.confidence != null && `, who are ${percent(v.confidence)} confident`}. {v.llm_grade && v.llm_grade !== v.grade && `They grade it “${gradeName(v.llm_grade).toLowerCase()}”${label ? "" : ", but the model’s grade counts"}. `}The model gives it a {chance(model.p_TP)} chance of being a real attack.</p>}
        {label && <p className="soft">A person graded it “{gradeName(label.grade).toLowerCase()}”{label.analyst && ` (${label.analyst})`}.</p>}

        {!!v?.cited_evidence?.length && (
          <section className="sec">
            <h2>Evidence the agents cite</h2>
            <dl>{v.cited_evidence.map((id, i) => <div key={i}><dt>{evidenceName(id)}</dt><dd className="mono">{named(id)}</dd></div>)}</dl>
          </section>
        )}
        {reasons.length > 0 && (
          <section className="sec">
            <h2>What moved the model’s grade</h2>
            <ul className="why">{reasons.map((r) => (
              <li key={r.name}>
                <span>{r.name}</span>
                <u><i className={r.value < 0 ? "minus" : ""} style={{ width: `${(100 * Math.abs(r.value)) / most}%` }} /></u>
                <b>{r.value < 0 ? "−" : "+"}{Math.abs(r.value).toFixed(2)}</b>
              </li>
            ))}</ul>
            <p className="soft">A longer bar did more for the grade “{gradeName(model.pred).toLowerCase()}”. Minus means it spoke against it.</p>
          </section>
        )}
      </div>
      <div className="side">
        <Decision c={c} session={session} reload={reload} />
        <section>
          <h2>How it got here</h2>
          <ol className="steps">{story.map((s, i) => (
            <li key={i} className={s.now ? "now" : ""}>
              <b>{s.title}</b><span>{s.text}</span>
              {s.ts && <time dateTime={new Date(s.ts * 1000).toISOString()}>{when(s.ts)}</time>}
            </li>
          ))}</ol>
        </section>
        {(c.status !== "escalated" || c.reason === "llm_unavailable") && (uploaded(c) ? label || unanswered : atLeast(session.role, "analyst")) && (
          <section>
            <h2>{unanswered ? "Was it a real attack?" : uploaded(c) ? "Graded it by mistake?" : "Is the grade wrong?"}</h2>
            <p className="soft">{unanswered && "Undoing the action leaves that open. "}{uploaded(c) ? "The model learns this organisation from your grades, so save the right one." : "Your correction helps train the next model."}{goesBack(c) && " If it was a real attack, the agents look for an action."}{c.status === "actioned" && " The action stays until somebody undoes it."}</p>
            <GradeForm path={`/cases/${c.case_id}/grade`} button="Save" done={reload} />
          </section>
        )}
      </div>
    </div>
  );
}

export function Case({ id, session }: { id: string; session: Session }) {
  const { data: c, error, reload } = useData<CaseDetail>(`/cases/${id}`);
  return (
    <>
      <a className="back" href="#/">All cases</a>
      <Loaded error={error} ready={!!c} reload={reload}>{c && <Body c={c} session={session} reload={reload} />}</Loaded>
    </>
  );
}
