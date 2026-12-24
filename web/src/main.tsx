import { StrictMode, useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { About } from "./About.tsx";
import { acceptToken, atLeast, loadSession, type Session } from "./api.ts";
import "./app.css";
import { Case } from "./Case.tsx";
import { Cases } from "./Cases.tsx";
import logo from "./logo.svg";
import { Model } from "./Model.tsx";
import { SpotChecks } from "./SpotChecks.tsx";
import { useAction, useData } from "./ui.tsx";
import { Upload } from "./Upload.tsx";
import { caseName } from "./words.ts";

const PAGES = [["/", "Cases"], ["/spot-checks", "Spot-checks"], ["/model", "Model"], ["/upload", "Upload"], ["/about", "How it works"]];

function usePath() {
  const read = () => location.hash.slice(1) || "/";
  const [path, set] = useState(read);
  useEffect(() => {
    const changed = () => { set(read()); scrollTo(0, 0); };
    addEventListener("hashchange", changed);
    return () => removeEventListener("hashchange", changed);
  }, []);
  return path;
}

/** Hugging Face's own page shows the app in a frame, where its sign-in cannot run: open that in a new tab. */
const tab = window.top === window ? undefined : "_blank";

function TokenForm({ use }: { use: (s: Session) => void }) {
  const [text, setText] = useState("");
  const { run, message } = useAction();
  return (
    <form onSubmit={(e) => { e.preventDefault(); void run(async () => { use(acceptToken(text)); return ""; }); }}>
      <label>Access token, if you were given one <input type="password" autoComplete="off" value={text} onChange={(e) => setText(e.target.value)} /></label>
      <button className="btn">Use it</button>
      {message}
    </form>
  );
}

type Status = {
  worker: { stage: string; error?: string | null; model?: string; model_error?: string | null; shadow?: string | null; shadow_error?: string | null } | null;
  jobs: Record<string, number>;
};

function StatusLine() {
  const { data } = useData<Status>("/status");
  if (!data) return null;
  const w = data.worker;
  const part = (name: string, value: string, error?: string | null) => `${name}: ${value}${error ? ` (${error})` : ""}`;
  return (
    <p>{[
      part("Worker", w?.stage ?? "not run here", w?.error),
      part("Model", w?.model ?? "n/a", w?.model_error),
      part("Shadow", w?.shadow ?? "off", w?.shadow_error),
      part("Jobs", Object.entries(data.jobs).map(([k, n]) => `${n} ${k}`).join(", ") || "none"),
    ].join(" · ")}</p>
  );
}

const Missing = ({ title, children }: { title: string; children: string }) => <section className="empty"><h1>{title}</h1><p>{children}</p><p><a href="#/">Go to the cases</a></p></section>;

function App() {
  const path = usePath();
  const [session, setSession] = useState<Session>();
  const [error, setError] = useState<string>();
  const main = useRef<HTMLElement>(null);
  useEffect(() => { loadSession().then(setSession, (e: Error) => setError(e.message)); }, []);
  const id = /^\/case\/(\d{1,15}:\d{1,15})$/.exec(path)?.[1];
  const title = id ? `Case ${caseName(id)}` : PAGES.find(([p]) => p === path)?.[1];
  useEffect(() => { document.title = title ? `${title} · TidySOC` : "TidySOC"; }, [title]);
  if (!session) return <main><p role="status" className={error ? "note bad" : "soft"}>{error ?? "Loading…"}</p></main>;

  const analyst = atLeast(session.role, "analyst");
  const page = () => {
    if (path === "/about") return <About />;
    if (!session.role) return <section className="empty"><h1>Sign in to see the cases</h1><p>This copy of TidySOC is not open to visitors. Use the access token you were given, at the bottom of the page.</p></section>;
    if (id) return <Case key={id} id={id} session={session} />;
    if (path === "/") return <Cases />;
    if (path === "/spot-checks") return analyst ? <SpotChecks /> : <Missing title="Spot-checks are for analysts">The owner of this copy decides who is an analyst.</Missing>;
    if (path === "/model") return <Model session={session} />;
    if (path === "/upload") return <Upload session={session} />;
    return <Missing title="This page does not exist">The address may be mistyped.</Missing>;
  };
  return (
    <>
      <a className="skip" href="#main" onClick={(e) => { e.preventDefault(); main.current?.focus(); }}>Skip to the content</a>
      <header><div>
        <a href="#/" className="logo"><img src={logo} alt="TidySOC" width="152" height="29" /></a>
        <nav aria-label="Pages">{PAGES.filter(([p]) => p !== "/spot-checks" || analyst).map(([p, name]) => (
          <a key={p} href={`#${p}`} aria-current={path === p || (p === "/" && id) ? "page" : undefined}>{name}</a>
        ))}</nav>
        <span className="who">{session.name ? `${session.name} (${session.role})` : session.role ? "Read-only demo" : ""}</span>
        {session.can_sign_in && (session.name
          ? <a className="btn" href="/logout">Sign out</a>
          : <a className="btn" href="/login/huggingface" target={tab}>Sign in with Hugging Face</a>)}
      </div></header>
      {/* a new person sees everything loaded again, with their own rights */}
      <main id="main" ref={main} tabIndex={-1} key={session.token}>{page()}</main>
      <footer>
        {session.role && <StatusLine key={session.token} />}
        {!session.name && <TokenForm use={setSession} />}
      </footer>
    </>
  );
}

createRoot(document.getElementById("root")!).render(<StrictMode><App /></StrictMode>);
