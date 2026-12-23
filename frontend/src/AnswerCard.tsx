import type { AskResult } from "./types";

const TITLES = { graph: "graph rag", hybrid: "hybrid", vector: "vector rag" };

interface Props { result: AskResult; active: string | null; onCite: (evidenceId: string) => void }

export default function AnswerCard({ result, active, onCite }: Props) {
  const { answer, retrieval } = result;
  return (
    <section className={`card answer ${retrieval.mode}`}>
      <h2>{TITLES[retrieval.mode]}</h2>
      {!answer ? (
        <>
          <p className="muted">Closest passages found by vector search:</p>
          <p className="passages">
            {retrieval.evidence.map((e) => (
              <button key={e.id} className={`cite ${active === e.id ? "on" : ""}`} onClick={() => onCite(e.id)}>
                {e.id} {e.doc_title}
              </button>
            ))}
          </p>
        </>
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
        <p className="muted">Not in these documents.</p>
      )}
    </section>
  );
}
