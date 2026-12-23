import type { AskResult, GraphData, Mode, Replays } from "./types";

async function getJson<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, init);
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    const detail = typeof body?.detail === "string" ? body.detail : `Request failed (${response.status})`;
    throw new Error(detail);
  }
  return response.json();
}

const NO_REPLAYS: Replays = { kind: "recorded", questions: [] };

/**
 * With a server, everything comes from its API, so the page never mixes a new graph with old
 * files. Without one (the static demo) it reads the files built into the site.
 */
export async function load(): Promise<{ live: boolean; graph: GraphData; replays: Replays }> {
  const health = await getJson<{ live: boolean }>("api/health").catch(() => null);
  const replays = await getJson<Replays>(health ? "api/replays" : "data/replays.json").catch(() => NO_REPLAYS);
  const graph = await getJson<GraphData>(health ? "api/graph" : "data/graph.json");
  return { live: health?.live ?? false, graph, replays };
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
  return getJson<{ title: string; entities: number; relations: number; rejected: number; failed_passages: number }>(
    "api/upload",
    { method: "POST", body: form },
  );
}
