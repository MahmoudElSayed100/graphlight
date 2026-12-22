import { MultiDirectedGraph } from "graphology";
import { useEffect, useMemo, useRef } from "react";
import Sigma from "sigma";
import type { GraphData, Hop } from "./types";

export const TYPE_COLORS: Record<string, string> = {
  PERSON: "#4c8df6", MACHINE: "#e0663a", ORGANIZATION: "#2fa98c", PLACE: "#8f9a3c",
  WORK: "#a66bd6", CONCEPT: "#d65c8a", AWARD: "#c99a17", EVENT: "#7c86a0",
};

interface Props {
  data: GraphData;
  path: Hop[];          // hops to light, in order
  step: number;         // how many of them are lit
  evidenceIds: Set<string>;
  selected: string | null;
  dark: boolean;
  reducedMotion: boolean;
  onSelect: (relationId: string | null) => void;
}

export default function GraphCanvas(props: Props) {
  const { data, path, step, dark, reducedMotion } = props;
  const container = useRef<HTMLDivElement>(null);
  const sigma = useRef<Sigma | null>(null);
  const light = useRef<() => void>(() => {});
  const state = useRef(props);
  state.current = props;

  const graph = useMemo(() => {
    const g = new MultiDirectedGraph();
    for (const e of data.entities) {
      g.addNode(e.id, {
        label: e.name, x: e.x, y: e.y,
        size: 2.5 + Math.min(9, Math.sqrt(e.degree) * 1.4),
        color: TYPE_COLORS[e.type] ?? "#888",
      });
    }
    for (const r of data.relations) {
      g.addEdgeWithKey(r.id, r.source, r.target, {
        label: r.type.replaceAll("_", " ").toLowerCase(), size: 1, type: "arrow",
      });
    }
    return g;
  }, [data]);

  useEffect(() => {
    if (!container.current) return;
    // Sets derived from the current props; recomputed on every refresh.
    let lit = new Set<string>();
    let litNodes = new Set<string>();
    let focus = false;
    const recompute = () => {
      const { path, step, evidenceIds, selected } = state.current;
      const shown = path.slice(0, step);
      lit = new Set(path.length ? shown.map((h) => h.relation_id) : evidenceIds);
      litNodes = new Set();
      if (selected && graph.hasEdge(selected)) lit.add(selected);
      for (const id of lit) {
        if (graph.hasEdge(id)) graph.extremities(id).forEach((n) => litNodes.add(n));
      }
      if (path.length) litNodes.add(path[0].from_id);
      focus = path.length > 0 || lit.size > 0;
    };
    const renderer = new Sigma(graph, container.current, {
      enableEdgeEvents: true,
      renderEdgeLabels: true,
      zIndex: true,
      labelFont: "system-ui, sans-serif",
      labelRenderedSizeThreshold: 7,
      nodeReducer: (node, attrs) => {
        if (!focus) return attrs;
        const dim = state.current.dark ? "#2a2f3a" : "#dfe2e7";
        return litNodes.has(node)
          ? { ...attrs, size: attrs.size + 3, forceLabel: true, zIndex: 2 }
          : { ...attrs, color: dim, label: "", zIndex: 0 };
      },
      edgeReducer: (edge, attrs) => {
        const base = state.current.dark ? "#3a4050" : "#cdd1d8";
        if (!focus) return { ...attrs, color: base, label: "" };
        if (lit.has(edge)) {
          const color = edge === state.current.selected ? "#ff5d5d" : "#f0a30a";
          return { ...attrs, color, size: 4, forceLabel: true, zIndex: 2 };
        }
        return { ...attrs, color: state.current.dark ? "#20242d" : "#eceef1", label: "" };
      },
    });
    renderer.on("clickEdge", ({ edge }) => state.current.onSelect(edge));
    renderer.on("clickStage", () => state.current.onSelect(null));
    light.current = recompute;
    recompute();
    renderer.refresh();
    sigma.current = renderer;
    return () => { renderer.kill(); sigma.current = null; };
  }, [graph]);

  useEffect(() => {
    const renderer = sigma.current;
    if (!renderer) return;
    const color = dark ? "#e8eaf0" : "#1b1e26";
    renderer.setSetting("labelColor", { color });
    renderer.setSetting("edgeLabelColor", { color });
    light.current(); // reducers read these sets, so they must be current before refresh
    renderer.refresh();
  }, [dark, graph, step, props.selected, props.evidenceIds, path]);

  // Frame the whole answer path once, so the animation happens in view.
  useEffect(() => {
    const renderer = sigma.current;
    if (!renderer) return;
    const nodes = new Set(path.flatMap((h) => [h.from_id, h.to_id]));
    if (!path.length) {
      for (const id of props.evidenceIds) {
        if (graph.hasEdge(id)) graph.extremities(id).forEach((n) => nodes.add(n));
      }
    }
    const points = [...nodes].map((n) => renderer.getNodeDisplayData(n)).filter((p) => p !== undefined);
    let target = { x: 0.5, y: 0.5, ratio: 1 };
    if (points.length) {
      const xs = points.map((p) => p.x), ys = points.map((p) => p.y);
      const span = Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys));
      target = {
        x: (Math.max(...xs) + Math.min(...xs)) / 2,
        y: (Math.max(...ys) + Math.min(...ys)) / 2,
        ratio: Math.min(1.1, Math.max(0.12, span * 1.7)),
      };
    }
    renderer.getCamera().animate(target, { duration: reducedMotion ? 0 : 700 });
  }, [path, props.evidenceIds, graph, reducedMotion]);

  return (
    <div
      ref={container}
      className="canvas"
      role="img"
      aria-label={`Knowledge graph with ${data.entities.length} entities and ${data.relations.length} relations. The same path is listed as text below.`}
    />
  );
}
