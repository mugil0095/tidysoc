import { useState } from "react";
import { GradeForm } from "./Case.tsx";
import { Loaded, useData } from "./ui.tsx";

export function SpotChecks() {
  const { data, error, reload } = useData<{ case_id: string }[]>("/spot-checks");
  const [done, setDone] = useState<string[]>([]);
  const open = (data ?? []).filter((c) => !done.includes(c.case_id)).length;
  return (
    <>
      <h1>Spot-checks</h1>
      <p className="lead">The model closes many alerts by itself. A random 2% of those are put here, so a person can catch its mistakes.</p>
      <Loaded error={error} ready={!!data} reload={reload}>
        <p className="soft">{open ? `${open} waiting for a check.` : "Nothing to check right now."}</p>
        <ul className="checks">{data?.map((c) => (
          <li key={c.case_id} className="card">
            <h2><a className="mono" href={`#/case/${c.case_id}`}>{c.case_id}</a></h2>
            {/* a saved one keeps its place, so the list does not jump under the mouse */}
            <GradeForm path={`/spot-checks/${c.case_id}`} button="Save grade" done={() => setDone((d) => [...d, c.case_id])} />
          </li>
        ))}</ul>
      </Loaded>
    </>
  );
}
