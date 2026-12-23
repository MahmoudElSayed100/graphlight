import { useCallback, useEffect, useMemo, useState } from "react";
import AnswerCard from "./AnswerCard";
import * as api from "./api";
import EvidenceList from "./EvidenceList";
import GraphCanvas, { TYPE_COLORS } from "./GraphCanvas";
import type { AskResult, Evidence, GraphData, Mode, Replays } from "./types";

const HOP_MS = 850;
const MODES: [Mode, string][] = [["graph", "Graph"], ["hybrid", "Hybrid"], ["vector", "Vector"]];

function useMedia(query: string) {
  const [matches, setMatches] = useState(() => window.matchMedia(query).matches);
  useEffect(() => {
    const media = window.matchMedia(query);
    const change = () => setMatches(media.matches);
    media.addEventListener("change", change);
    return () => media.removeEventListener("change", change);
  }, [query]);
  return matches;
}

export default function App() {
  const [data, setData] = useState<GraphData | null>(null);
  const [replays, setReplays] = useState<Replays>({ kind: "recorded", questions: [] });
  const [live, setLive] = useState(false);
  const [mode, setMode] = useState<Mode>("graph");
  const [compare, setCompare] = useState(true);
  const [question, setQuestion] = useState("");
  const [results, setResults] = useState<Partial<Record<Mode, AskResult>>>({});
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  const [step, setStep] = useState(0);
  const [runKey, setRunKey] = useState(0);
  const [pathIndex, setPathIndex] = useState(0);
  const [active, setActive] = useState<string | null>(null);
  const systemDark = useMedia("(prefers-color-scheme: dark)");
  const reducedMotion = useMedia("(prefers-reduced-motion: reduce)");
  const [theme, setTheme] = useState<boolean | null>(null);
  const dark = theme ?? systemDark;

  useEffect(() => { document.documentElement.dataset.theme = dark ? "dark" : "light"; }, [dark]);

  useEffect(() => {
    api.load().then(
      ({ live, graph, replays }) => { setLive(live); setData(graph); setReplays(replays); },
      () => setError("Could not load the graph."),
    );
  }, []);

  const shown = results[mode];
  const paths = useMemo(() => shown?.retrieval.paths ?? [], [shown]);
  const path = useMemo(() => paths[pathIndex]?.hops ?? [], [paths, pathIndex]);
  const evidence = useMemo(() => shown?.retrieval.evidence ?? [], [shown]);
  const evidenceIds = useMemo(
    () => new Set(evidence.flatMap((e) => (e.relation_id ? [e.relation_id] : []))),
    [evidence],
  );

  // Light the path one hop at a time.
  useEffect(() => {
    if (reducedMotion) { setStep(path.length); return; }
    setStep(0);
    let n = 0;
    const timer = window.setInterval(() => {
      n += 1;
      setStep(n);
      if (n >= path.length) window.clearInterval(timer);
    }, HOP_MS);
    return () => window.clearInterval(timer);
  }, [path, runKey, reducedMotion]);

  const show = (next: Partial<Record<Mode, AskResult>>) => {
    setResults(next);
    setPathIndex(0);
    setActive(null);
    setRunKey((k) => k + 1);
  };

  const askReplays = (id: string) => {
    const item = replays.questions.find((q) => q.id === id)!;
    setQuestion(item.question);
    setError("");
    show(item.results);
  };

  const askLive = async (event: React.FormEvent) => {
    event.preventDefault();
    if (question.trim().length < 3) return;
    setError("");
    setBusy("Thinking…");
    try {
      const wanted: Mode[] = compare && mode !== "vector" ? [mode, "vector"] : [mode];
      const got = await Promise.all(wanted.map((m) => api.ask(question, m)));
      show(Object.fromEntries(got.map((r) => [r.retrieval.mode, r])));
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy("");
    }
  };

  const onUpload = async (file: File | undefined) => {
    if (!file) return;
    setError("");
    setBusy(`Reading ${file.name}…`);
    try {
      const r = await api.upload(file);
      setData(await api.fetchGraph());
      show({});
      setError(`Added ${r.title}: ${r.entities} entities, ${r.relations} relations (${r.rejected} rejected for lack of proof).`);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy("");
    }
  };

  const pickEvidence = useCallback((e: Evidence) => setActive(e.id), []);
  const selectEdge = useCallback(
    (relationId: string | null) => {
      if (!relationId) { setActive(null); return; }
      const found = evidence.find((e) => e.relation_id === relationId);
      setActive(found ? found.id : `edge:${relationId}`);
    },
    [evidence],
  );

  if (!data) return <p className="loading" role="status">{error || "Loading the graph…"}</p>;

  const names = new Map(data.entities.map((e) => [e.id, e.name]));
  const activeEvidence = evidence.find((e) => e.id === active);
  const clicked = active?.startsWith("edge:") ? data.relations.find((r) => r.id === active.slice(5)) : undefined;
  const clickedDoc = clicked && data.documents.find((d) => d.id === data.chunks[clicked.chunk_id].doc_id);
  const selectedEdge = clicked?.id ?? activeEvidence?.relation_id ?? null;
  const sampleReplays = replays.kind === "sample" && !live;
  const sampleGraph = data.provenance === "sample";
  const badge = live
    ? `Live mode${sampleGraph ? " · sample graph" : ""}`
    : sampleGraph
      ? "Sample data"
      : `Recorded runs${replays.recorded_on ? ` · ${replays.recorded_on} · ${replays.model}` : ""}`;
  const needsLiveMode = !live && replays.questions.length === 0;

  return (
    <>
      <header>
        <h1><span aria-hidden="true">●—●</span> Graphlight</h1>
        <p>Ask a question and watch the answer travel through a knowledge graph.</p>
        <span className={`badge ${live ? "live" : ""}`}>{badge}</span>
        <button className="ghost" onClick={() => setTheme(!dark)} aria-label="Switch colour theme">{dark ? "☀" : "☾"}</button>
      </header>

      {sampleGraph && (
        <p className="notice">
          <b>Sample data.</b> The graph{sampleReplays ? " and answers were" : " was"} written by hand from real Wikipedia
          sentences; no language model produced {sampleReplays ? "them" : "it"}. Paths and passages come from the real retrieval code.
        </p>
      )}

      <main>
        <aside>
          {live && (
            <form onSubmit={askLive}>
              <label htmlFor="q" className="sr">Your question</label>
              <input id="q" value={question} onChange={(e) => setQuestion(e.target.value)} maxLength={500}
                placeholder="How is Ada Lovelace connected to the Turing Award?" />
              <button type="submit" disabled={!!busy}>Ask</button>
            </form>
          )}
          <div className="controls">
            <div className="segmented" role="radiogroup" aria-label="Retrieval mode">
              {MODES.map(([value, label]) => (
                <button key={value} role="radio" aria-checked={mode === value}
                  onClick={() => { setMode(value); setPathIndex(0); setActive(null); }}>{label}</button>
              ))}
            </div>
            <label><input type="checkbox" checked={compare} onChange={(e) => setCompare(e.target.checked)} /> Compare with vector</label>
          </div>

          {replays.questions.length > 0 && (
            <nav aria-label="Suggested questions" className="suggested">
              {replays.questions.map((q) => (
                <button key={q.id} className={question === q.question ? "on" : ""} onClick={() => askReplays(q.id)}>
                  {q.question}
                </button>
              ))}
            </nav>
          )}
          {needsLiveMode && <p>Nothing to replay yet. Start the server with an API key to ask questions.</p>}
          {live && (
            <label className="upload">
              Add your own PDF, TXT or Markdown
              <input type="file" accept=".pdf,.txt,.md" disabled={!!busy}
                onChange={(e) => { onUpload(e.target.files?.[0]); e.target.value = ""; }} />
            </label>
          )}
          <p role="status" className="status">{busy || error}</p>

          <div aria-live="polite">
            {shown && <AnswerCard result={shown} sample={sampleReplays} active={active} onCite={setActive} />}
            {shown && compare && mode !== "vector" && results.vector && (
              <AnswerCard result={results.vector} sample={sampleReplays} active={null}
                onCite={(id) => { setMode("vector"); setActive(id); }} />
            )}
          </div>
        </aside>

        <div className="stage">
          <GraphCanvas data={data} path={path} step={step} evidenceIds={evidenceIds} selected={selectedEdge}
            dark={dark} reducedMotion={reducedMotion} onSelect={selectEdge} />
          <ul className="legend" aria-label="Entity types">
            {Object.entries(TYPE_COLORS).map(([type, color]) => (
              <li key={type}><i style={{ background: color }} />{type.toLowerCase()}</li>
            ))}
          </ul>
          {clicked && (
            <div className="popover" role="dialog" aria-label="Evidence for this edge">
              <p><b>{names.get(clicked.source)}</b> {clicked.type.replaceAll("_", " ").toLowerCase()} <b>{names.get(clicked.target)}</b></p>
              <blockquote>“{clicked.quote}”</blockquote>
              {clickedDoc?.source_url && <a href={clickedDoc.source_url} target="_blank" rel="noreferrer">{clickedDoc.title}, Wikipedia</a>}
              <button className="ghost" onClick={() => setActive(null)} aria-label="Close">✕</button>
            </div>
          )}
        </div>

        <div className="below">
          {paths.length > 0 && (
            <section className="card">
              <div className="path-head">
                <h2>Path</h2>
                {paths.map((_, i) => (
                  <button key={i} className={`chip ${i === pathIndex ? "on" : ""}`} onClick={() => setPathIndex(i)}
                    aria-label={`Path ${i + 1}`} aria-pressed={i === pathIndex}>{i + 1}</button>
                ))}
                <button className="ghost" onClick={() => setRunKey((k) => k + 1)}>↻ Replay</button>
              </div>
              <ol className="path">
                <li className="node">{names.get(path[0]?.from_id)}</li>
                {path.map((hop, i) => {
                  const r = data.relations.find((x) => x.id === hop.relation_id)!;
                  const forward = r.source === hop.from_id;
                  return (
                    <li key={hop.relation_id} className={i < step ? "lit" : ""}>
                      <button onClick={() => selectEdge(r.id)}>
                        {forward ? "" : "← "}{r.type.replaceAll("_", " ").toLowerCase()}{forward ? " →" : ""}
                      </button>
                      <span className="node">{names.get(hop.to_id)}</span>
                    </li>
                  );
                })}
              </ol>
            </section>
          )}
          {evidence.length > 0 && (
            <section className="card">
              <h2>Evidence</h2>
              <EvidenceList items={evidence} data={data} active={active} onPick={pickEvidence} />
            </section>
          )}
        </div>
      </main>
      <footer>
        Text from Wikipedia under CC BY-SA 4.0; each passage links to the exact revision used.
      </footer>
    </>
  );
}
