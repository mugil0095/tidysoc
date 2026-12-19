import { useState } from "react";
import { atLeast, call, type Session } from "./api.ts";
import { Loaded, useAction, useData } from "./ui.tsx";
import { featureName, GRADES, percent } from "./words.ts";

type Mix = Record<string, number>;
type Health = {
  available?: false; detail?: string; n: number; capped: boolean; level: string; model_version: string;
  pred_mix: Mix; ref_pred_mix: Mix; features: { feature: string; psi: number }[];
  retrain: { recommended: boolean; reasons: string[]; new_labels: number; min_labels: number };
};
type Shadow = {
  available: boolean; candidate: string; production: string; n: number; agreement: number | null;
  route_changes: { to_crew: number; to_fast_path: number };
  labelled: { n: number; production_accuracy: number | null; candidate_accuracy: number | null };
  gate: { incidents: number; min_incidents: number };
};
type Promotion = {
  candidate: string | null; production: string | null; ready: boolean; rollback_to: string | null;
  checks: { check: string; ok: boolean; detail: string }[];
};

const LEVELS: Record<string, string> = {
  ok: "Recent alerts look like the ones the model learned from", watch: "Recent alerts have changed a little",
  drift: "Recent alerts look different from the ones the model learned from", too_few: "Too few recent alerts to tell",
};

function UpToDate({ h }: { h: Health }) {
  return (
    <>
      <p className={`level ${h.level}`}><i />{LEVELS[h.level] ?? h.level}</p>
      <p className="soft">{h.n.toLocaleString()} {h.n === 1 ? "alert" : "alerts"} scored by {h.model_version}{h.capped && " (the latest ones only)"}.</p>
      {h.n > 0 && (
        <div className="scroll"><table>
          <thead><tr><th>Grade</th><th>Recent alerts</th><th>Training data</th></tr></thead>
          <tbody>{Object.entries(GRADES).map(([g, name]) => <tr key={g}><td>{name}</td><td>{percent(h.pred_mix[g] ?? 0)}</td><td>{percent(h.ref_pred_mix[g] ?? 0)}</td></tr>)}</tbody>
        </table></div>
      )}
      <p>{h.retrain.recommended ? `Time to train a new model: ${h.retrain.reasons.join("; ")}.` : `No new training needed yet: ${h.retrain.new_labels} of ${h.retrain.min_labels} new corrections from people.`}</p>
      {h.features.length > 0 && (
        <details>
          <summary>What changed the most</summary>
          <div className="scroll"><table>
            <thead><tr><th>Signal</th><th>Change (PSI)</th></tr></thead>
            <tbody>{h.features.slice(0, 15).map((f) => <tr key={f.feature}><td>{featureName(f.feature)}</td><td>{f.psi.toFixed(2)}</td></tr>)}</tbody>
          </table></div>
          <p className="soft">Under 0.1 is stable, over 0.25 is a real change. With few alerts these numbers are always high.</p>
        </details>
      )}
    </>
  );
}

function NextModel({ s }: { s: Shadow }) {
  return (
    <>
      <p>{s.candidate} scores the same alerts as {s.production} and decides nothing.</p>
      <div className="meter" role="img" aria-label={`${s.gate.incidents} of ${s.gate.min_incidents} alerts compared`}><i style={{ width: `${Math.min(100, (100 * s.gate.incidents) / s.gate.min_incidents)}%` }} /></div>
      <p className="soft">{s.gate.incidents} of the {s.gate.min_incidents} alerts needed for a fair comparison.</p>
      {s.n > 0 && <p>They agree on {percent(s.agreement)} of grades. {s.candidate} would send {s.route_changes.to_crew} more to the agents and close {s.route_changes.to_fast_path} more by itself.</p>}
      {s.labelled.n > 0 && <p>On {s.labelled.n} alerts graded by people, {s.production} was right {percent(s.labelled.production_accuracy)} of the time and {s.candidate} {percent(s.labelled.candidate_accuracy)}.</p>}
    </>
  );
}

/** Two clicks for the two actions that change which model decides. */
function Confirm({ label, sure, act }: { label: string; sure: string; act: () => void }) {
  const [asked, ask] = useState(false);
  if (!asked) return <button className="btn" onClick={() => ask(true)}>{label}</button>;
  return (
    <div className="two">
      <button className="btn main" onClick={() => { ask(false); act(); }}>{sure}</button>
      <button className="btn" onClick={() => ask(false)}>Cancel</button>
    </div>
  );
}

export function Model({ session }: { session: Session }) {
  const [hours, setHours] = useState(24);
  const health = useData<Health>(`/model/health?hours=${hours}`);
  const shadow = useData<Shadow>("/model/shadow");
  const promo = useData<Promotion>("/model/promotion");
  const { busy, run, message } = useAction();
  const admin = atLeast(session.role, "admin");
  const change = (path: string, body: object, text: string) => run(async () => {
    try {
      const r = await call<{ production: string }>(path, body);
      return `${r.production} ${text} The worker switches within 30 seconds.`;
    } finally {
      for (const part of [promo, shadow, health]) void part.reload();
    }
  });
  const h = health.data, s = shadow.data, p = promo.data;
  return (
    <>
      <div className="bar">
        <h1>Model</h1>
        <label>Alerts from the last{" "}
          <select value={hours} onChange={(e) => setHours(Number(e.target.value))}>
            <option value={24}>24 hours</option><option value={168}>7 days</option><option value={720}>30 days</option>
          </select>
        </label>
      </div>
      <div className="cards">
        <section className="card">
          <h2>Is it still up to date?</h2>
          <Loaded error={health.error} ready={!!h} reload={health.reload}>{h && (h.available === false ? <p>{h.detail}</p> : <UpToDate h={h} />)}</Loaded>
        </section>
        <section className="card">
          <h2>The next model</h2>
          <Loaded error={shadow.error} ready={!!s} reload={shadow.reload}>{s && (s.available ? <NextModel s={s} /> : <p>No new model is waiting.</p>)}</Loaded>
        </section>
        <section className="card">
          <h2>Changing the model</h2>
          <Loaded error={promo.error} ready={!!p} reload={promo.reload}>{p && (
            <>
              <p>{p.production ? `${p.production} makes the decisions now.` : "No model is in charge yet."}{p.candidate && (p.ready ? ` ${p.candidate} passed every check.` : ` ${p.candidate} has not passed every check.`)}</p>
              <ul className="list">{p.checks.map((c) => (
                <li key={c.check} className={c.ok ? "pass" : "fail"}><b>{c.ok ? "Passed" : "Not yet"}</b><span>{c.check}<span className="soft">{c.detail}</span></span></li>
              ))}</ul>
              {admin && !busy && p.candidate && p.ready && (
                <Confirm label={`Promote ${p.candidate}`} sure={`Yes, promote ${p.candidate}`} act={() => change("/model/promote", { version: p.candidate }, "is in charge.")} />
              )}
              {admin && !busy && p.rollback_to && (
                <Confirm label={`Go back to ${p.rollback_to}`} sure={`Yes, go back to ${p.rollback_to}`} act={() => change("/model/rollback", { to: p.rollback_to }, "is in charge again.")} />
              )}
              {message}
              {!admin && <p className="soft">Only an admin can change the model.</p>}
            </>
          )}</Loaded>
        </section>
      </div>
    </>
  );
}
