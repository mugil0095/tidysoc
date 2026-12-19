import { type ReactNode, useCallback, useEffect, useRef, useState } from "react";
import { call } from "./api.ts";

/** Loads `path`, again on reload(). An answer that arrives after the page moved on is dropped. */
export function useData<T>(path: string) {
  const [state, set] = useState<{ data?: T; error?: string; path?: string }>({});
  const turn = useRef(0);
  const reload = useCallback(async () => {
    const mine = ++turn.current;
    try {
      const data = await call<T>(path);
      if (mine === turn.current) set({ data, path });
    } catch (e) {
      if (mine === turn.current) set((old) => ({ data: old.path === path ? old.data : undefined, error: (e as Error).message, path }));
    }
  }, [path]);
  useEffect(() => {
    void reload();
    return () => { turn.current++; };
  }, [reload]);
  const fresh = state.path === path;
  return { data: fresh ? state.data : undefined, error: fresh ? state.error : undefined, reload };
}

/** Runs one action at a time and keeps what came of it, for a message next to the button. */
export function useAction() {
  const [busy, setBusy] = useState(false);
  const [note, setNote] = useState<{ ok: boolean; text: string } | null>(null);
  const run = async (step: () => Promise<string>) => {
    if (busy) return;
    setBusy(true);
    setNote(null);
    try {
      setNote({ ok: true, text: await step() });
    } catch (e) {
      setNote({ ok: false, text: (e as Error).message });
    } finally {
      setBusy(false);
    }
  };
  return { busy, run, message: <p role="status" className={note ? (note.ok ? "note ok" : "note bad") : "note"}>{note?.text}</p> };
}

export function Loaded({ error, ready, reload, children }: { error?: string; ready: boolean; reload: () => void; children: ReactNode }) {
  return (
    <>
      {error && <p className="note bad" role="alert">{error} <button className="link" onClick={reload}>Try again</button></p>}
      {ready ? children : !error && <p className="soft" role="status">Loading…</p>}
    </>
  );
}
