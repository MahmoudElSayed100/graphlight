import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import "./kit/kit.css";
import "./styles.css";
import App from "./App";
import { explorer } from "./explorer";
import { mount } from "./kit/kit.js";
import Lenis from "./kit/vendor/lenis.mjs";

createRoot(document.getElementById("root")!).render(<StrictMode><App /></StrictMode>);

const list = () => explorer.questions.map((q, i) => `  ${i + 1}  ${q.question}`).join("\n");

/** Scroll to the graph first, then light the path, so the first hop is seen. */
function play(index: number) {
  const question = explorer.questions[index];
  explorer.glide(document.getElementById("explorer"));
  if (question) window.setTimeout(() => explorer.suggest(question.id), 900);
}

const kit = mount({
  project: "graphlight",
  repo: "https://github.com/MahmoudElSayed100/graphlight",
  sections: [{ id: "ask", layout: "scatter" }, { id: "how", layout: "grid" }, { id: "why", layout: "clusters" }],
  quips: ["built with caffeine & verbatim quotes", "every edge has a receipt"],
  commands: {
    ask: {
      help: "ask <number>, or ask alone to list the questions",
      run(arg, { close }) {
        if (!arg) return explorer.questions.length ? list() : "no questions yet.";
        const index = Number(arg) - 1;
        if (!explorer.questions[index]) return `no question ${arg}. try 'ask'.`;
        close();
        play(index);
      },
    },
    mode: {
      help: "mode graph, mode hybrid or mode vector",
      run(arg) {
        if (arg !== "graph" && arg !== "hybrid" && arg !== "vector") return "modes: graph, hybrid, vector";
        explorer.setMode(arg);
        return `mode: ${arg}`;
      },
    },
  },
  Lenis,
});
explorer.glide = kit.glide;
document.getElementById("term")!.addEventListener("click", kit.openTerminal);
document.getElementById("play")!.addEventListener("click", (event) => { event.preventDefault(); play(0); });
