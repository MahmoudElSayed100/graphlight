import type { AskResult } from "./types";

const TITLES = { graph: "Graph RAG", hybrid: "Hybrid", vector: "Plain vector RAG" };

interface Props { result: AskResult; active: string | null; onCite: (evidenceId: string) => void }

export default function AnswerCard({ result, active, onCite }: Props) {
  const { answer, retrieval } = result;
  return (
    <section className={`card answer ${retrieval.mode}`}>
      <h2>{TITLES[retrieval.mode]}</h2>
      {answer.answerable ? (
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
