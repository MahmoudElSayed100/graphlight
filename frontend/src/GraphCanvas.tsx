import { MultiDirectedGraph } from "graphology";
import { useEffect, useMemo, useRef, useState } from "react";
import Sigma from "sigma";
import type { GraphData, Hop } from "./types";

/** Every colour comes from the design kit's tokens, so the graph follows the theme. */
export const TYPE_TOKENS: Record<string, string> = {
  PERSON: "--violet", MACHINE: "--neon", ORGANIZATION: "--ok", PLACE: "--edge",
  WORK: "--violet-dim", CONCEPT: "--bad", AWARD: "--warn", EVENT: "--muted",
};

function readPalette() {
  const style = getComputedStyle(document.documentElement);
  const token = (name: string) => style.getPropertyValue(name).trim();
  return {
    label: token("--text"), plate: token("--card"), rest: token("--line"), edge: token("--violet-dim"),
    lit: token("--violet"), pulse: token("--neon"), picked: token("--bad"),
    types: Object.fromEntries(Object.entries(TYPE_TOKENS).map(([type, name]) => [type, token(name)])),
  };
}

const PLATE = 18; // height of a name's background, px
const NAMED_HUBS = 9; // how many names the opening view shows

interface Props {
  data: GraphData;
  path: Hop[];          // hops to light, in order
  step: number;         // how many of them are lit
  evidenceIds: Set<string>;
  selected: string | null;
  reducedMotion: boolean;
  onSelect: (relationId: string | null) => void;
}

export default function GraphCanvas(props: Props) {
  const { data, path, step, reducedMotion } = props;
  const container = useRef<HTMLDivElement>(null);
  const overlay = useRef<HTMLCanvasElement>(null);
  const sigma = useRef<Sigma | null>(null);
  const palette = useRef(readPalette());
  const light = useRef<() => void>(() => {});
  const state = useRef(props);
  state.current = props;

  const graph = useMemo(() => {
    const g = new MultiDirectedGraph();
    const hubs = new Set([...data.entities].sort((a, b) => b.degree - a.degree).slice(0, NAMED_HUBS).map((e) => e.id));
    for (const e of data.entities) {
      g.addNode(e.id, {
        label: e.name, x: e.x, y: e.y, hub: hubs.has(e.id),
        size: 3 + Math.min(9, Math.sqrt(e.degree) * 1.5),
        entity: e.type,
      });
    }
    for (const r of data.relations) g.addEdgeWithKey(r.id, r.source, r.target, { size: 1, type: "arrow" });
    return g;
  }, [data]);

  // Safari can run this before the stylesheet arrives, and sigma refuses a container without a height.
  // So the graph is drawn once its box has a size, and follows that size afterwards.
  const [sized, setSized] = useState(false);
  useEffect(() => {
    const box = container.current;
    if (!box) return;
    const watch = new ResizeObserver(() => {
      if (!box.clientWidth || !box.clientHeight) return;
      setSized(true);
      sigma.current?.resize();
      sigma.current?.scheduleRefresh();
    });
    watch.observe(box);
    return () => watch.disconnect();
  }, []);

  useEffect(() => {
    const box = container.current;
    if (!box || !sized) return;
    palette.current = readPalette();
    // Sets derived from the current props; recomputed before every refresh.
    let lit = new Set<string>();
    let litNodes = new Set<string>();
    let focus = false;
    const recompute = () => {
      const { path, step, evidenceIds, selected } = state.current;
      lit = new Set(path.length ? path.slice(0, step).map((h) => h.relation_id) : evidenceIds);
      litNodes = new Set();
      if (selected && graph.hasEdge(selected)) lit.add(selected);
      for (const id of lit) {
        if (graph.hasEdge(id)) graph.extremities(id).forEach((n) => litNodes.add(n));
      }
      if (path.length) litNodes.add(path[0].from_id);
      focus = path.length > 0 || lit.size > 0;
    };
    // Names go right, below, left or above their node, wherever they cover least.
    let obstacles: { x: number; y: number }[] = [];
    let plates: [number, number, number][] = [];
    const place = (x: number, y: number, gap: number, width: number): [number, number, number] => {
      const spots = [[x + gap, y - PLATE / 2], [x - width / 2, y + gap], [x - gap - width, y - PLATE / 2], [x - width / 2, y - gap - PLATE]];
      const cost = ([px, py]: number[]) =>
        obstacles.filter((o) => o.x > px - 6 && o.x < px + width + 6 && o.y > py - 6 && o.y < py + PLATE + 6).length
        + 5 * plates.filter(([qx, qy, qw]) => qx < px + width && px < qx + qw && Math.abs(qy - py) < PLATE).length
        + (px < 0 || py < 0 || px + width > box.clientWidth || py + PLATE > box.clientHeight ? 20 : 0);
      const [px, py] = spots.reduce((best, spot) => (cost(spot) < cost(best) ? spot : best));
      plates.push([px, py, width]);
      return [px, py, width];
    };
    const renderer = new Sigma(graph, box, {
      enableEdgeEvents: true,
      zIndex: true,
      labelFont: "'JetBrains Mono', monospace",
      labelSize: 12,
      labelRenderedSizeThreshold: 8,
      defaultDrawNodeLabel: (context, node, settings) => {
        if (!node.label) return;
        context.font = `${settings.labelSize}px ${settings.labelFont}`;
        const [x, y, width] = place(node.x, node.y, node.size + 8, context.measureText(node.label).width + 8);
        context.globalAlpha = 0.82;
        context.fillStyle = palette.current.plate;
        context.beginPath();
        context.roundRect(x, y, width, PLATE, 5);
        context.fill();
        context.globalAlpha = 1;
        context.fillStyle = palette.current.label;
        context.fillText(node.label, x + 4, y + 13);
      },
      // Sigma's default hover box is white, which hides light labels in the dark theme.
      defaultDrawNodeHover: (context, node, settings) => {
        if (!node.label) return;
        context.font = `${settings.labelSize}px ${settings.labelFont}`;
        const width = context.measureText(node.label).width;
        context.fillStyle = palette.current.plate;
        context.strokeStyle = palette.current.lit;
        context.beginPath();
        context.roundRect(node.x + node.size + 2, node.y - 11, width + 12, 22, 6);
        context.fill();
        context.stroke();
        context.fillStyle = palette.current.label;
        context.fillText(node.label, node.x + node.size + 8, node.y + 4);
      },
      nodeReducer: (node, attrs) => {
        const color = palette.current.types[attrs.entity];
        if (!focus) return { ...attrs, color, forceLabel: attrs.hub, label: attrs.hub ? attrs.label : "" };
        return litNodes.has(node)
          ? { ...attrs, color, size: attrs.size + 3, forceLabel: true, zIndex: 2 }
          : { ...attrs, color: palette.current.rest, label: "", zIndex: 0 };
      },
      edgeReducer: (edge, attrs) => {
        if (!focus) return { ...attrs, color: palette.current.edge };
        if (!lit.has(edge)) return { ...attrs, color: palette.current.rest };
        const color = edge === state.current.selected ? palette.current.picked : palette.current.lit;
        return { ...attrs, color, size: 3.5, zIndex: 2 };
      },
    });
    renderer.on("beforeRender", () => {
      const at = (node: string) => renderer.graphToViewport(graph.getNodeAttributes(node) as { x: number; y: number });
      plates = [];
      obstacles = (focus ? [...litNodes] : graph.nodes()).map(at);
      for (const node of litNodes) { // the discs themselves, not only their centres
        const { x, y } = at(node);
        const r = renderer.scaleSize(graph.getNodeAttribute(node, "size") + 3);
        for (let a = 0; a < 8; a += 1) obstacles.push({ x: x + r * Math.cos(a * 0.785), y: y + r * Math.sin(a * 0.785) });
      }
      for (const id of lit) {
        if (!graph.hasEdge(id)) continue;
        const [a, b] = graph.extremities(id).map(at);
        for (let t = 0.1; t < 1; t += 0.1) obstacles.push({ x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t });
      }
    });
    renderer.on("clickEdge", ({ edge }) => state.current.onSelect(edge));
    renderer.on("clickStage", () => state.current.onSelect(null));
    // The page scrolls over the graph. Zoom with ctrl or cmd and the wheel, a pinch, or the buttons.
    const camera = renderer.getCamera();
    const outer = box.parentElement!;
    const wheel = (e: WheelEvent) => { camera.enabledZooming = e.ctrlKey || e.metaKey; };
    const wheelDone = () => { camera.enabledZooming = true; };
    const touch = (e: TouchEvent) => { renderer.getTouchCaptor().enabled = e.touches.length > 1; };
    outer.addEventListener("wheel", wheel, { capture: true, passive: true });
    outer.addEventListener("wheel", wheelDone, { passive: true });
    outer.addEventListener("touchstart", touch, { capture: true, passive: true });
    light.current = recompute;
    recompute();
    renderer.refresh();
    sigma.current = renderer;
    void document.fonts.load("12px 'JetBrains Mono'").catch(() => {}).then(() => sigma.current === renderer && renderer.refresh());
    const recolour = () => { palette.current = readPalette(); renderer.refresh(); };
    window.addEventListener("k-theme", recolour);

    // The light itself: halos on the lit nodes and a spark running along each lit hop.
    let frame = 0;
    const draw = (time: number) => {
      frame = requestAnimationFrame(draw);
      const canvas = overlay.current;
      const context = canvas?.getContext("2d");
      if (!canvas || !context) return;
      const { width, height } = renderer.getDimensions();
      const ratio = window.devicePixelRatio || 1;
      if (canvas.width !== Math.round(width * ratio)) canvas.width = Math.round(width * ratio);
      if (canvas.height !== Math.round(height * ratio)) canvas.height = Math.round(height * ratio);
      context.setTransform(ratio, 0, 0, ratio, 0, 0);
      context.clearRect(0, 0, width, height);
      if (!focus) return;
      const at = (node: string) => renderer.graphToViewport(graph.getNodeAttributes(node) as { x: number; y: number });
      const colors = palette.current;
      for (const node of litNodes) {
        const { x, y } = at(node);
        const radius = renderer.scaleSize((graph.getNodeAttribute(node, "size") as number) + 3);
        context.beginPath();
        context.arc(x, y, radius + 5, 0, Math.PI * 2);
        context.strokeStyle = colors.lit;
        context.globalAlpha = 0.45;
        context.lineWidth = 2;
        context.shadowColor = colors.lit;
        context.shadowBlur = 16;
        context.stroke();
      }
      if (state.current.reducedMotion) return;
      context.globalAlpha = 1;
      context.fillStyle = colors.pulse;
      context.shadowColor = colors.pulse;
      context.shadowBlur = 14;
      const { path, step } = state.current;
      path.slice(0, step).forEach((hop, i) => {
        if (!graph.hasNode(hop.from_id) || !graph.hasNode(hop.to_id)) return;
        const from = at(hop.from_id), to = at(hop.to_id);
        const t = (time / 1300 + i * 0.33) % 1;
        context.beginPath();
        context.arc(from.x + (to.x - from.x) * t, from.y + (to.y - from.y) * t, 4, 0, Math.PI * 2);
        context.fill();
      });
    };
    frame = requestAnimationFrame(draw);
    return () => {
      outer.removeEventListener("wheel", wheel, { capture: true });
      outer.removeEventListener("wheel", wheelDone);
      outer.removeEventListener("touchstart", touch, { capture: true });
      window.removeEventListener("k-theme", recolour); cancelAnimationFrame(frame); renderer.kill();
      sigma.current = null;
    };
  }, [graph, sized]);

  useEffect(() => {
    const renderer = sigma.current;
    if (!renderer) return;
    light.current(); // reducers read these, so they must be current before refresh
    renderer.refresh();
  }, [graph, sized, step, props.selected, props.evidenceIds, path]);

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
        ratio: Math.min(1.1, Math.max(0.16, span * 1.8)),
      };
    }
    renderer.getCamera().animate(target, { duration: reducedMotion ? 0 : 700 });
  }, [path, props.evidenceIds, graph, sized, reducedMotion]);

  const zoom = (factor: number | null) => {
    const camera = sigma.current?.getCamera();
    if (!camera) return;
    const ratio = factor === null ? 1 : camera.getBoundedRatio(camera.getState().ratio * factor);
    camera.animate(factor === null ? { x: 0.5, y: 0.5, ratio } : { ratio }, { duration: reducedMotion ? 0 : 250 });
  };

  return (
    <div className="viewport">
      <div className="drawing" role="img"
        aria-label={`Knowledge graph with ${data.entities.length} entities and ${data.relations.length} relations. The same path is listed as text below.`}>
        <div ref={container} className="canvas" />
        <canvas ref={overlay} className="glow" aria-hidden="true" />
      </div>
      <div className="zoom">
        <button onClick={() => zoom(1 / 1.5)} aria-label="Zoom in">+</button>
        <button onClick={() => zoom(1.5)} aria-label="Zoom out">−</button>
        <button onClick={() => zoom(null)} aria-label="Show the whole graph">⤢</button>
      </div>
    </div>
  );
}
