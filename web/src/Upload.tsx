import { useState } from "react";
import { atLeast, call, type Session } from "./api.ts";
import { Loaded, useAction, useData } from "./ui.tsx";

type Format = { max_incidents?: number; files_a_day?: number; max_rows: number; max_bytes: number; required: string[]; kept_as_typed: string[]; template: string };

export function Upload({ session }: { session: Session }) {
  const { data: f, error, reload } = useData<Format>("/alerts/format");
  const [file, setFile] = useState<File>();
  const { busy, run, message } = useAction();
  const send = () => run(async () => {
    if (!file) throw new Error("Choose a CSV file first.");
    if (f && file.size > f.max_bytes) throw new Error(`This file is too big. The limit is ${Math.round(f.max_bytes / 1024 / 1024)} MB.`);
    const r = await call<{ rows: number; incidents: string[] }>("/alerts", file);
    return `${r.rows} rows received, ${r.incidents.length} ${r.incidents.length === 1 ? "case" : "cases"} started. They show up under Cases as they are processed.`;
  });
  return (
    <>
      <h1>Try it with your own alerts</h1>
      <Loaded error={error} ready={!!f} reload={reload}>{f && (
        <div className="case">
          <div>
            <p className="lead">Upload a CSV file with up to {f.max_rows.toLocaleString()} rows{f.max_incidents && ` and ${f.max_incidents} incidents, ${f.files_a_day} files a day`}. Only you and the admins can see your cases.</p>
            <section className="sec">
              <h2>Before you upload</h2>
              <p><b>Do not use real company data in this demo.</b> Names, addresses and titles are replaced by numbers before anything is stored. These columns are kept exactly as typed: {f.kept_as_typed.join(", ")}.</p>
              <p>The model is clearly weaker on organisations it has never seen, and yours is new to it. Do not rely on its grades.</p>
            </section>
            <section className="sec">
              <h2>What the file needs</h2>
              <p>Required columns: {f.required.join(", ")}. The other columns of Microsoft’s GUIDE dataset are optional.</p>
              <pre tabIndex={0} role="region" aria-label="Example file">{f.template}</pre>
              <a className="btn" download="tidysoc-example.csv" href={`data:text/csv;charset=utf-8,${encodeURIComponent(f.template)}`}>Download this example</a>
            </section>
          </div>
          <div className="side">
            <section className="panel">
              <h2>Your file</h2>
              {atLeast(session.role, "uploader") ? (
                <>
                  <label className="file"><input type="file" accept=".csv,text/csv" onChange={(e) => setFile(e.target.files?.[0])} />{file ? file.name : "Choose a CSV file"}</label>
                  <button className="btn main wide" disabled={busy} onClick={send}>{busy ? "Uploading…" : "Upload"}</button>
                  {message}
                </>
              ) : <p>{session.name ? "Your role cannot upload." : "Sign in to upload."}</p>}
            </section>
          </div>
        </div>
      )}</Loaded>
    </>
  );
}
