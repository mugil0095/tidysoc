// The only place that talks to the server. The token lives in memory, never on disk.

export type Grade = "TruePositive" | "BenignPositive" | "FalsePositive";
export type Role = "viewer" | "uploader" | "analyst" | "approver" | "admin";
export type Proposal = { action: string; target_col: string | null; target_value: string | null; reason: string };
export type CaseRow = {
  case_id: string; status: string; reason: string | null; approvers_needed: number | null; created_at: number;
  grade: Grade | null; p_tp: number | null; proposal: Proposal | null; summary: string | null;
};
export type AuditEvent = { event: string; ts: number; detail_json: string | null };
export type CaseDetail = {
  case_id: string; status: string; reason: string | null; approvers_needed: number | null; proposal_id: string;
  verdict: { grade: Grade; llm_grade?: Grade; confidence?: number; summary?: string; cited_evidence?: string[] } | null;
  proposal: Proposal | null; audit: AuditEvent[];
  same_action: Record<string, string>; // the other cases an approval settles: their proposal_id
  stands_in: string[]; // the other cases in which its approved action stands: an undo counts for them too
  approvals: { decision: string; approver?: string; ts: number }[];
  labels: { grade: Grade; analyst?: string; source: string; ts: number }[];
};
export type Session = { name: string | null; role: Role | null; token: string | null; can_sign_in: boolean };

const ROLES: Role[] = ["viewer", "uploader", "analyst", "approver", "admin"];
export const atLeast = (have: Role | null, need: Role) => have !== null && ROLES.indexOf(have) >= ROLES.indexOf(need);

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

let token: string | null = null;
let pasted = false;

export async function loadSession(): Promise<Session> {
  const r = await fetch("/session");
  if (!r.ok) throw new ApiError(r.status, "The app is not answering. Try again in a minute.");
  const s: Session = await r.json();
  token = s.token;
  pasted = false;
  return s;
}

/** Uses a token somebody was given. The server checks it on every request; here it only says which buttons to show. */
export function acceptToken(text: string): Session {
  let claims: { sub?: string; role?: Role };
  try {
    claims = JSON.parse(atob(text.trim().split(".")[1].replace(/-/g, "+").replace(/_/g, "/")));
  } catch {
    throw new ApiError(0, "That is not a TidySOC token. Paste the whole text you were given.");
  }
  token = text.trim();
  pasted = true;
  return { name: claims.sub ?? null, role: claims.role ?? null, token, can_sign_in: false };
}

export async function call<T>(path: string, body?: object | File): Promise<T> {
  const send = () => fetch("/api" + path, {
    method: body ? "POST" : "GET",
    headers: {
      ...(token ? { Authorization: `Bearer ${token}` } : {}),
      ...(body ? { "Content-Type": body instanceof File ? body.type || "text/csv" : "application/json" } : {}),
    },
    body: body instanceof File ? body : body && JSON.stringify(body),
  });
  let r: Response;
  try {
    r = await send();
    if (r.status === 401 && !pasted && token) { // the one-hour token ran out: ask for a new one, once
      await loadSession();
      r = await send();
    }
  } catch (e) {
    if (e instanceof ApiError) throw e;
    throw new ApiError(0, "No answer from the app. Check your connection.");
  }
  if (r.ok) return r.json();
  if (r.status === 401) throw new ApiError(401, "You are signed out, or your token has expired. Sign in again.");
  if (r.status === 403) throw new ApiError(403, "Your role cannot do this.");
  let detail: unknown;
  try {
    detail = (await r.json()).detail;
  } catch { /* not JSON, e.g. the host's own error page */ }
  throw new ApiError(r.status, typeof detail === "string" ? detail.replace(/^./, (c) => c.toUpperCase()) : `Something went wrong (error ${r.status}).`);
}
