import { useState } from "react";
import { atLeast, call, type Session } from "./api.ts";
import { GradeForm, NameHint } from "./Case.tsx";
import defenderExample from "./defender-example.json?url";
import r from "./results.json"; // written by scripts/write_results.py from results/
import { Loaded, useAction, useData } from "./ui.tsx";
import { type Agreement, caseName, percent, type Received, received, remember, worth } from "./words.ts";

type Format = { max_incidents?: number; files_a_day?: number; max_rows: number; max_bytes: number; required: string[]; kept_as_typed: string[]; template: string };
type Progress = { graded: number; steps: number[]; next: string[]; agreement: Agreement };

/** One handful of incidents. The list stays as it is while they are graded, so it does not jump under the mouse. */
function Handful({ next, graded }: { next: string[]; graded: () => void }) {
  const [cases] = useState(next);
  return (
    <>
      <NameHint cases={cases} />
      <ul className="teach">{cases.map((id) => (
        <li key={id}>
          <h3 className="mono">{caseName(id)}</h3>
          <GradeForm path={`/cases/${id}/grade`} button="Save" done={graded} />
        </li>
      ))}</ul>
    </>
  );
}

/** How often the model agrees with the team, once it knows the organisation: with fewer grades it says little. */
function Trust({ a, graded, least }: { a: Agreement; graded: number; least: number }) {
  return (
    <section className="panel">
      <h2>How far can you trust it?</h2>
      {a.compared < least ? <p>The model is being compared with your grades: {a.compared} of {graded} so far. Look again in a few minutes.</p> : (
        <>
          <ul className="facts">
            <li><b>{a.same} of {a.compared}</b>incidents got the same grade from the model as from your team. It had not been told yours.</li>
            {a.attacks > 0 && <li><b>{a.found} of {a.attacks}</b>real attacks were found.</li>}
          </ul>
          <p>{worth(a, r.trust)}</p>
          <p className="fine">The test: {r.trust.same.reduce((n, g) => n + g.organisations, 0)} organisations that were new to the model. It agreed with {percent(r.trust.agreed)} of their grades and got {percent(r.trust.later)} of the next ones right, so this comparison is a little too optimistic. If your team grades only what the model got wrong, it looks worse here than it is.</p>
        </>
      )}
    </section>
  );
}

function Teach() {
  const { data: p, error, reload } = useData<Progress>("/alerts/grades");
  const goal = p?.steps.find((s) => s > p.graded) ?? p?.graded ?? 0;
  const last = p?.steps.at(-1) ?? 0;
  return (
    <Loaded error={error} ready={!!p} reload={reload}>{p && (p.graded > 0 || p.next.length > 0) && (<>
      <section className={p.next.length ? "panel act" : "panel"}>
        {p.next.length > 0 && <span className="flag"><i />Needs you</span>}
        <h2>Teach it your organisation</h2>
        <p>{p.graded >= p.steps[0] ? "It has learned from your grades, and your other incidents are graded with them." : "Say what these incidents really were. The model learns from your answers."}</p>
        <div className="gauge" role="img" aria-label={`${p.graded} of ${goal} graded`}><i style={{ width: `${(100 * p.graded) / goal}%` }} /></div>
        <p>{p.graded} of {goal} graded.{p.graded < goal && !p.next.length && " Upload more incidents to go on."}{p.graded < last && ` After ${last} you see here how far you can trust it.`}</p>
        <Handful key={Math.floor(p.graded / p.steps[0])} next={p.next} graded={reload} />
        <p className="fine">The app picks them at random. From harmless ones alone it would learn to miss attacks. Your grades count for your organisation only.</p>
      </section>
      {p.graded >= last && <Trust a={p.agreement} graded={p.graded} least={last} />}
    </>)}</Loaded>
  );
}

export function Upload({ session }: { session: Session }) {
  const { data: f, error, reload } = useData<Format>("/alerts/format");
  const [uploads, setUploads] = useState(0);
  const may = atLeast(session.role, "uploader");
  const [file, setFile] = useState<File>();
  const { busy, run, message } = useAction();
  const send = () => run(async () => {
    if (!file) throw new Error("Choose a file first.");
    if (f && file.size > f.max_bytes) throw new Error(`This file is too big. The limit is ${Math.round(f.max_bytes / 1024 / 1024)} MB.`);
    const got = await call<Received & Record<"typed" | "names", Record<string, string>>>("/alerts", file);
    remember(got.typed); // first: these always fit into the browser's storage, a large file's names may not
    remember(got.names);
    setUploads(uploads + 1);
    return received(got);
  });
  return (
    <>
      <h1>Try it with your own alerts</h1>
      <Loaded error={error} ready={!!f} reload={reload}>{f && (
        <div className="case">
          <div>
            <p className="lead">Upload an export from Microsoft Defender or a CSV file, with up to {f.max_rows.toLocaleString()} rows of evidence{f.max_incidents && ` and ${f.max_incidents} incidents, ${f.files_a_day} files a day`}. Only you and the admins can see your cases and decide on them.</p>
            <section className="sec">
              <h2>Before you upload</h2>
              <p><b>Do not use real company data in this demo.</b> Names, addresses and titles are replaced by numbers before anything is stored. These columns are kept exactly as typed: {f.kept_as_typed.join(", ")}. Only this browser keeps your own names and incident ids, so that you can read your cases.{session.can_sign_in && " Signing out deletes them."}</p>
              <p>The model has never seen your organisation. In a test, {percent(r.new_customer[0].unasked)} of the real attacks at such organisations closed as harmless without a question to a person. With 5 incidents graded by their own people it was {percent(r.new_customer[5].unasked)}, with 20 it was {percent(r.new_customer[20].unasked)}, and with a file of 50 it was {percent(r.new_customer[50].unasked)}. The agents check every incident that your team has not graded yet, but do not rely on them for what the model misses: only {r.rescued.k} of {r.rescued.n} attacks that model {r.rescued.model} missed reached a person that way. So grade about 20 incidents first.</p>
            </section>
            <section className="sec">
              <h2>What the file needs</h2>
              <p><b>From Microsoft Defender:</b> what Microsoft Graph returns for <span className="mono">/security/incidents?$expand=alerts&$top=50</span>, saved as a JSON file.</p>
              <p><b>From any other tool:</b> a CSV file with the columns {f.required.join(", ")}. The other columns of Microsoft’s GUIDE dataset are optional.</p>
              <p><b>Incidents your team has graded:</b> the model learns from them, and the agents leave them alone. Include the real attacks: from harmless ones alone it learns to miss attacks. In Defender the grade is the classification. In a CSV file it is the column IncidentGrade, with TruePositive, BenignPositive or FalsePositive on every row of the incident.</p>
              <p>Give every alert its own AlertId. When you find that an incident was a real attack, closed ones come back to you: those that share an alert with it, and those that are most like it and began at most a day later. New ones that are most like it wait for you too, even if the model sees no attack in them. So do those where the model is not sure.</p>
              <p>Later you can upload your next export as it is. Rows you sent before count once. A finished incident with new alerts is checked again, unless a person has already decided it.</p>
              <pre tabIndex={0} role="region" aria-label="Example file">{f.template}</pre>
              <p className="two">
                <a className="btn" download="tidysoc-example.csv" href={`data:text/csv;charset=utf-8,${encodeURIComponent(f.template)}`}>Download this example</a>
                <a className="btn" download="tidysoc-defender-example.json" href={defenderExample}>Download a Defender example</a>
              </p>
            </section>
          </div>
          <div className="side">
            <section className="panel">
              <h2>Your file</h2>
              {may ? (
                <>
                  <label className="file"><input type="file" accept=".csv,.json" onChange={(e) => setFile(e.target.files?.[0])} />{file ? file.name : "Choose a file"}</label>
                  <button className="btn main wide" disabled={busy} onClick={send}>{busy ? "Uploading…" : "Upload"}</button>
                  {message}
                </>
              ) : <p>{session.name ? "Your role cannot upload." : "Sign in to upload."}</p>}
            </section>
            {may && <Teach key={uploads} />}
          </div>
        </div>
      )}</Loaded>
    </>
  );
}
