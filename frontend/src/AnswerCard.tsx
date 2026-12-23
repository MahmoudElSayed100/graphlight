import type { AskResult } from "./types";

const TITLES = { graph: "Graph RAG", hybrid: "Hybrid", vector: "Plain vector RAG" };
const SAMPLE_NOTE = "Written by hand";

interface Props { result: AskResult; sample: boolean; active: string | null; onCite: (evidenceId: string) => void }

export default function AnswerCard({ result, sample, active, onCite }: Props) {
  const { answer, retrieval } = result;
  return (
    <section className={`card answer ${retrieval.mode}`}>
      <h2>{TITLES[retrieval.mode]}{sample && answer && <em> · {SAMPLE_NOTE}</em>}</h2>
      {!answer ? (
        <p className="refused">
          No answer here: writing one needs a model. Vector search really did return these passages:{" "}
          {retrieval.evidence.map((e) => (
            <button key={e.id} className="cite" onClick={() => onCite(e.id)}>{e.id} {e.doc_title}</button>
          ))}
        </p>
      ) : answer.answerable ? (
        <p>
          {answer.claims.map((claim, i) => (
            <span key={i}>
              {claim.text}
              {claim.citations.map((c) => (
                <button key={c} className={`cite ${active === c ? "on" : ""}`} onClick={() => onCite(c)}
                  aria-label={`Show evidence ${c}`}>{c}</button>
              ))}{" "}
            </span>
          ))}
        </p>
      ) : (
        <p className="refused">Not in these documents.</p>
      )}
    </section>
  );
}
