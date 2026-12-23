import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import AnswerCard from "./AnswerCard";
import * as api from "./api";
import { explorer } from "./explorer";
import EvidenceList from "./EvidenceList";
import GraphCanvas, { TYPE_TOKENS } from "./GraphCanvas";
import { theme } from "./kit/kit.js";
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
  const reducedMotion = useMedia("(prefers-reduced-motion: reduce)");
  const [dark, setDark] = useState(() => theme.get() === "dark");
  const narrow = useMedia("(max-width: 860px)");
  const controls = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const change = () => setDark(theme.get() === "dark");
    window.addEventListener("k-theme", change);
    return () => window.removeEventListener("k-theme", change);
  }, []);

  useEffect(() => {
    api.load().then(
      ({ live, graph, replays }) => { setLive(live); setData(graph); setReplays(replays); },
      () => setError("Could not load the graph."),
    );
  }, []);

  const shown = results[mode];
  const paths = useMemo(() => shown?.retrieval.paths ?? [], [shown]);
  // Never draw a hop the graph does not have (answers saved against an older graph).
  const known = useMemo(() => new Set(data?.relations.map((r) => r.id)), [data]);
  const path = useMemo(
    () => (paths[pathIndex]?.hops ?? []).filter((h) => known.has(h.relation_id)),
    [paths, pathIndex, known],
  );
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

  // On a phone, put the questions and the graph on screen together before the path lights up.
  const reveal = () => { if (narrow) explorer.glide(controls.current); };

  const askModel = async (text: string) => {
    if (text.trim().length < 3) return;
    setError("");
    setBusy("Thinking…");
    try {
      const wanted: Mode[] = compare && mode !== "vector" ? [mode, "vector"] : [mode];
      const got = await Promise.all(wanted.map((m) => api.ask(text, m)));
      show(Object.fromEntries(got.map((r) => [r.retrieval.mode, r])));
      reveal();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy("");
    }
  };

  // In live mode a suggested question goes to the model; otherwise its saved result is shown.
  const suggest = (id: string) => {
    const item = replays.questions.find((q) => q.id === id)!;
    setQuestion(item.question);
    setError("");
    if (live) {
      void askModel(item.question);
    } else {
      show(item.results);
      reveal();
    }
  };

  const chooseMode = (next: Mode) => { setMode(next); setPathIndex(0); setActive(null); };

  useEffect(() => { Object.assign(explorer, { questions: replays.questions, suggest, setMode: chooseMode }); });

  const askLive = (event: React.FormEvent) => {
    event.preventDefault();
    void askModel(question);
  };

  const onUpload = async (file: File | undefined) => {
    if (!file) return;
    setError("");
    setBusy(`Reading ${file.name}…`);
    try {
      const r = await api.upload(file);
      setData(await api.fetchGraph());
      show({});
      setError(`Added ${r.title}: ${r.entities} entities, ${r.relations} relations (${r.rejected} rejected for lack of proof${r.failed_passages ? `, ${r.failed_passages} passages failed` : ""}).`);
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
  const scripted = data.provenance === "scripted" || (!live && replays.kind === "scripted");
  const badge = scripted
    ? { text: live ? "Scripted demo graph" : "Scripted demo", title: "The graph and answers were written by hand. Search and path finding run for real." }
    : live
      ? { text: "Live", title: "Answers come from the model." }
      : { text: `Recorded${replays.recorded_on ? ` · ${replays.recorded_on} · ${replays.model}` : ""}`, title: "Saved results of real runs." };
  const needsLiveMode = !live && replays.questions.length === 0;

  return (
    <div className="k-window explorer" id="explorer">
      <header>
        guest@elsayed.engineer: ~/graphlight
      </header>
      <div className="panes">
        <div className="side">
          <div className="ask" ref={controls}>
            {live && (
              <form onSubmit={askLive}>
                <label htmlFor="q" className="sr">Your question</label>
                <input id="q" className="k-field" value={question} onChange={(e) => setQuestion(e.target.value)} maxLength={500}
                  placeholder="How is John McCarthy connected to Alonzo Church?" />
                <button type="submit" className="k-btn primary" disabled={!!busy}>Ask</button>
              </form>
            )}
            <div className="controls">
              <div className="segmented" role="radiogroup" aria-label="Retrieval mode">
                {MODES.map(([value, label]) => (
                  <button key={value} role="radio" aria-checked={mode === value}
                    onClick={() => chooseMode(value)}>{label}</button>
                ))}
              </div>
              <label><input type="checkbox" checked={compare} onChange={(e) => setCompare(e.target.checked)} /> Compare with vector</label>
              <span className="k-chip" title={badge.title}>{badge.text}</span>
            </div>
            {replays.questions.length > 0 && (
              <nav aria-label="Suggested questions" data-lenis-prevent={shown ? "" : undefined} className={`suggested ${shown ? "short" : ""}`}>
                {replays.questions.map((q) => (
                  <button key={q.id} className={question === q.question ? "on" : ""} disabled={!!busy}
                    onClick={() => suggest(q.id)}>{q.question}</button>
                ))}
              </nav>
            )}
            {needsLiveMode && <p>Start the server with an API key to ask questions.</p>}
            {live && (
              <label className="upload">
                Add your own PDF, TXT or Markdown
                <input type="file" accept=".pdf,.txt,.md" disabled={!!busy}
                  onChange={(e) => { onUpload(e.target.files?.[0]); e.target.value = ""; }} />
              </label>
            )}
            <p role="status" className="status">{busy || error}</p>
          </div>

          <div className="answers" aria-live="polite">
            {shown && <AnswerCard result={shown} active={active} onCite={setActive} />}
            {shown && compare && mode !== "vector" && results.vector && (
              <AnswerCard result={results.vector} active={null}
                onCite={(id) => { setMode("vector"); setActive(id); }} />
            )}
          </div>
        </div>

        <div className="content">
        <div className="stage">
          <GraphCanvas data={data} path={path} step={step} evidenceIds={evidenceIds} selected={selectedEdge}
            dark={dark} reducedMotion={reducedMotion} onSelect={selectEdge} />
          <ul className="legend" aria-label="Entity types">
            {Object.entries(TYPE_TOKENS).filter(([type]) => data.entities.some((e) => e.type === type)).map(([type, token]) => (
              <li key={type}><i style={{ background: `var(${token})` }} />{type.toLowerCase()}</li>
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
                <li className="lit"><span className="node">{names.get(path[0]?.from_id)}</span></li>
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
        </div>
      </div>
      <p className="credit">
        Text from Wikipedia under CC BY-SA 4.0 (shortened, headings and reference sections removed); each passage links to the exact revision used.
      </p>
    </div>
  );
}
