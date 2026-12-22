import { useEffect, useRef } from "react";
import type { Evidence, GraphData } from "./types";

interface Props { items: Evidence[]; data: GraphData; active: string | null; onPick: (e: Evidence) => void }

/** The passage with the supporting sentence marked. */
function Passage({ text, quote }: { text: string; quote: string }) {
  const at = text.indexOf(quote);
  if (at < 0 || quote === text) return <p>{text}</p>;
  return <p>{text.slice(0, at)}<mark>{quote}</mark>{text.slice(at + quote.length)}</p>;
}

export default function EvidenceList({ items, data, active, onPick }: Props) {
  const current = useRef<HTMLLIElement>(null);
  useEffect(() => { current.current?.scrollIntoView({ block: "nearest" }); }, [active]);
  return (
    <ol className="evidence">
      {items.map((e) => {
        const doc = data.documents.find((d) => d.id === e.doc_id);
        const passage = data.chunks[e.chunk_id]?.text;
        return (
          <li key={e.id} ref={active === e.id ? current : null} className={active === e.id ? "on" : ""}>
            <button className="head" onClick={() => onPick(e)}>
              <span className="tag">{e.id}</span>
              {e.triple ? (
                <span><b>{e.triple[0]}</b> <i>{e.triple[1].replaceAll("_", " ").toLowerCase()}</i> <b>{e.triple[2]}</b></span>
              ) : (
                <span>Passage from <b>{e.doc_title}</b></span>
              )}
            </button>
            {e.kind === "relation" ? <blockquote>“{e.text}”</blockquote> : <blockquote className="clamp">{e.text}</blockquote>}
            <details>
              <summary>Show in context</summary>
              {passage && <Passage text={passage} quote={e.text} />}
              {doc?.source_url && (
                <p className="source">
                  <a href={doc.source_url} target="_blank" rel="noreferrer">{doc.title}, Wikipedia</a> · {doc.license}
                </p>
              )}
            </details>
          </li>
        );
      })}
    </ol>
  );
}
