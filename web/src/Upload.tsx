import { useState } from "react";
import { atLeast, call, type Session } from "./api.ts";
import { GradeForm } from "./Case.tsx";
import r from "./results.json"; // written by scripts/write_results.py from results/
import { Loaded, useAction, useData } from "./ui.tsx";
import { caseName, percent, remember } from "./words.ts";

type Format = { max_incidents?: number; files_a_day?: number; max_rows: number; max_bytes: number; required: string[]; kept_as_typed: string[]; template: string };
type Progress = { graded: number; steps: number[]; next: string[] };

/** One handful of incidents. The list stays as it is while they are graded, so it does not jump under the mouse. */
function Handful({ next, graded }: { next: string[]; graded: () => void }) {
  const [cases] = useState(next);
  return (
    <>
      {cases.some((id) => caseName(id) === id) && <p>Numbers instead of your own ids? This browser does not know them. Upload the file again to see them. Nothing is counted twice.</p>}
      <ul className="teach">{cases.map((id) => (
        <li key={id}>
          <h3 className="mono">{caseName(id)}</h3>
          <GradeForm path={`/cases/${id}/grade`} button="Save" done={graded} />
        </li>
      ))}</ul>
    </>
  );
}

function Teach() {
  const { data: p, error, reload } = useData<Progress>("/alerts/grades");
  const goal = p?.steps.find((s) => s > p.graded) ?? p?.graded ?? 0;
  const learned = p?.steps.filter((s) => s <= p.graded).at(-1);
  return (
    <Loaded error={error} ready={!!p} reload={reload}>{p && (p.graded > 0 || p.next.length > 0) && (
      <section className={p.next.length ? "panel act" : "panel"}>
        {p.next.length > 0 && <span className="flag"><i />Needs you</span>}
        <h2>Teach it your organisation</h2>
        <p>{learned ? `It has learned from ${learned} of your grades. Your other incidents are graded again with them.` : "Say what these incidents really were. The model learns from your answers."}</p>
        <div className="gauge" role="img" aria-label={`${p.graded} of ${goal} graded`}><i style={{ width: `${(100 * p.graded) / goal}%` }} /></div>
        <p>{p.graded} of {goal} graded.{p.graded < goal && !p.next.length && " Upload more incidents to go on."}</p>
        <Handful key={Math.floor(p.graded / p.steps[0])} next={p.next} graded={reload} />
        <p className="fine">The app picks them at random. From harmless ones alone it would learn to miss attacks. Your grades count for your organisation only.</p>
      </section>
    )}</Loaded>
  );
}

export function Upload({ session }: { session: Session }) {
  const { data: f, error, reload } = useData<Format>("/alerts/format");
  const [uploads, setUploads] = useState(0);
  const may = atLeast(session.role, "uploader");
  const [file, setFile] = useState<File>();
  const { busy, run, message } = useAction();
  const send = () => run(async () => {
    if (!file) throw new Error("Choose a CSV file first.");
    if (f && file.size > f.max_bytes) throw new Error(`This file is too big. The limit is ${Math.round(f.max_bytes / 1024 / 1024)} MB.`);
    const got = await call<{ rows: number; incidents: string[]; decided: string[]; typed: Record<string, string> }>("/alerts", file);
    remember(got.typed);
    setUploads(uploads + 1);
    const kept = got.decided.map(caseName).join(", ");
    return `${got.rows} rows received, ${got.incidents.length} ${got.incidents.length === 1 ? "incident" : "incidents"} found. They show up under Cases as they are processed.${kept && ` A person has already decided these, so their new alerts are not checked: ${kept}.`}`;
  });
  return (
    <>
      <h1>Try it with your own alerts</h1>
      <Loaded error={error} ready={!!f} reload={reload}>{f && (
        <div className="case">
          <div>
            <p className="lead">Upload a CSV file with up to {f.max_rows.toLocaleString()} rows{f.max_incidents && ` and ${f.max_incidents} incidents, ${f.files_a_day} files a day`}. Only you and the admins can see your cases and decide on them.</p>
            <section className="sec">
              <h2>Before you upload</h2>
              <p><b>Do not use real company data in this demo.</b> Names, addresses and titles are replaced by numbers before anything is stored. These columns are kept exactly as typed: {f.kept_as_typed.join(", ")}. Your incident ids are kept in this browser only, so you can recognise them.</p>
              <p>The model has never seen your organisation. In a test, it took {percent(r.new_customer[0].tp_missed_rate)} of the real attacks at such organisations for harmless. With 5 incidents graded by their own people it was {percent(r.new_customer[5].tp_missed_rate)}, and with 20 it was {percent(r.new_customer[20].tp_missed_rate)}. So the agents check every incident you upload, and the model closes none by itself.</p>
            </section>
            <section className="sec">
              <h2>What the file needs</h2>
              <p>Required columns: {f.required.join(", ")}. The other columns of Microsoft’s GUIDE dataset are optional.</p>
              <p>Give every alert its own AlertId. When you find that an incident was a real attack, closed ones that share an alert with it come back to you.</p>
              <p>Later you can upload your next export as it is. Rows you sent before count once. A finished incident with new alerts is checked again, unless a person has already decided it.</p>
              <pre tabIndex={0} role="region" aria-label="Example file">{f.template}</pre>
              <a className="btn" download="tidysoc-example.csv" href={`data:text/csv;charset=utf-8,${encodeURIComponent(f.template)}`}>Download this example</a>
            </section>
          </div>
          <div className="side">
            <section className="panel">
              <h2>Your file</h2>
              {may ? (
                <>
                  <label className="file"><input type="file" accept=".csv,text/csv" onChange={(e) => setFile(e.target.files?.[0])} />{file ? file.name : "Choose a CSV file"}</label>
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
