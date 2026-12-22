import type { AskResult, GraphData, Mode, Recorded } from "./types";

async function getJson<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, init);
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    const detail = typeof body?.detail === "string" ? body.detail : `Request failed (${response.status})`;
    throw new Error(detail);
  }
  return response.json();
}

/** Live mode exists only when a server answers and says it has a key. */
export async function load(): Promise<{ live: boolean; graph: GraphData; runs: Recorded }> {
  const live = await getJson<{ live: boolean }>("api/health").then((h) => h.live, () => false);
  const runs = await getJson<Recorded>("data/runs.json").catch(() => ({ questions: [] }) as Recorded);
  const graph = await getJson<GraphData>(live ? "api/graph" : "data/graph.json");
  return { live, graph, runs };
}

export const fetchGraph = () => getJson<GraphData>("api/graph");

export const ask = (question: string, mode: Mode) =>
  getJson<AskResult>("api/ask", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, mode }),
  });

export function upload(file: File) {
  const form = new FormData();
  form.append("file", file);
  return getJson<{ title: string; entities: number; relations: number; rejected: number }>(
    "api/upload",
    { method: "POST", body: form },
  );
}
