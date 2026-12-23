export type Mode = "vector" | "graph" | "hybrid";

export interface Doc { id: string; title: string; source_url: string; license: string }
export interface Entity { id: string; name: string; type: string; aliases: string[]; x: number; y: number; degree: number }
export interface Relation { id: string; source: string; target: string; type: string; chunk_id: string; quote: string }
export interface GraphData {
  provenance: "extracted" | "scripted";
  documents: Doc[];
  entities: Entity[];
  relations: Relation[];
  chunks: Record<string, { doc_id: string; text: string }>;
}
export interface Evidence {
  id: string;
  kind: "chunk" | "relation";
  chunk_id: string;
  doc_id: string;
  doc_title: string;
  text: string;
  relation_id: string | null;
  triple: [string, string, string] | null;
}
export interface Hop { relation_id: string; from_id: string; to_id: string }
export interface AskResult {
  retrieval: { mode: Mode; evidence: Evidence[]; paths: { hops: Hop[] }[]; linked_entities: string[] };
  answer: { answerable: boolean; claims: { text: string; citations: string[] }[] } | null;
}
export interface Replays {
  kind: "scripted" | "recorded";
  recorded_on?: string;
  model?: string;
  questions: { id: string; question: string; results: Record<Mode, AskResult> }[];
}
