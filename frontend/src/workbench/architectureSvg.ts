import dagre from "@dagrejs/dagre";
import type { Graph, GraphNode, Project, ValidationReport } from "../types";
import { edgeContract } from "../lanePorts.ts";

export type ArchitectureExportOptions = {
  path: string[];
  depth: number;
  direction: "LR" | "TB";
  theme: "light" | "dark" | "black";
  labels: boolean;
  format?: "natural" | "slide";
  textMode?: "outline" | "editable";
};

export type Panel = {
  path: string[];
  graph: Graph;
  title: string;
  number: number;
  children: Map<string, number>;
};
export type Point = { x: number; y: number };
export type CardSize = {
  width: number;
  height: number;
  handles: Record<string, Point>;
};
export type RoutedEdge = {
  id: string;
  points: Point[];
  label: string;
  labelPosition?: Point;
};
export type PanelLayout = {
  panel: Panel;
  width: number;
  height: number;
  x: number;
  y: number;
  positions: Map<string, Point>;
  edges: RoutedEdge[];
};
export type ArchitectureLayout = {
  width: number;
  height: number;
  panels: PanelLayout[];
  nodes: number;
  headingX?: number;
  headingY?: number;
};
export type ArchitectureSvgResult = {
  svg: string;
  fallback?: number;
  width: number;
  height: number;
  panels: number;
  nodes: number;
};

export const cardKey = (panel: Panel, node: GraphNode) =>
  JSON.stringify([...panel.path, node.id]);

function graphAt(project: Project, path: string[]) {
  let graph = project.graph;
  const labels = [];
  for (const id of path) {
    const node = graph.nodes.find((node) => node.id === id);
    if (!node?.data.body)
      throw new Error("The selected graph is no longer available.");
    graph = node.data.body;
    labels.push(node.data.label);
  }
  return { graph, labels };
}

export function maximumArchitectureDepth(graph: Graph): number {
  return Math.max(
    0,
    ...graph.nodes.map((node) =>
      node.data.body ? 1 + maximumArchitectureDepth(node.data.body) : 0,
    ),
  );
}

/** Expand scopes, not computation steps: a shared loop is never unrolled. */
export function collectArchitecturePanels(
  project: Project,
  options: ArchitectureExportOptions,
) {
  if (!Number.isInteger(options.depth) || options.depth < 0)
    throw new Error("Depth must be a non-negative integer.");
  const root = graphAt(project, options.path);
  const panels: Panel[] = [];
  let nodes = 0;
  function add(graph: Graph, path: string[], title: string, depth: number) {
    const panel: Panel = {
      path,
      graph,
      title,
      number: panels.length + 1,
      children: new Map(),
    };
    panels.push(panel);
    nodes += graph.nodes.length;
    if (nodes > 350 || panels.length > 65)
      throw new Error(
        "This export is too large. Reduce the depth or choose a smaller graph.",
      );
    if (depth > 0) {
      for (const node of graph.nodes) {
        if (!node.data.body) continue;
        const child = add(
          node.data.body,
          [...path, node.id],
          title + " / " + node.data.label,
          depth - 1,
        );
        panel.children.set(node.id, child.number);
      }
    }
    return panel;
  }
  add(
    root.graph,
    options.path,
    root.labels.length ? root.labels.join(" / ") : "Model root",
    options.depth,
  );
  return { panels, nodes };
}

const MARGIN = 24;
const HEADER = 54;
const GAP = 24;
const TITLE = 84;

function layoutPanel(
  panel: Panel,
  sizes: Map<string, CardSize>,
  options: ArchitectureExportOptions,
  report: ValidationReport | null,
): PanelLayout {
  const graph = panel.graph;
  const layout = new dagre.graphlib.Graph({ multigraph: true });
  layout.setGraph({
    rankdir: options.direction,
    ranksep: 65,
    nodesep: 35,
    edgesep: 24,
    marginx: MARGIN,
    marginy: MARGIN,
  });
  layout.setDefaultEdgeLabel(() => ({}));
  const measured = new Map(
    graph.nodes.map((node) => {
      const size = sizes.get(cardKey(panel, node));
      if (!size) throw new Error("A node has not been measured.");
      layout.setNode(node.id, { width: size.width, height: size.height });
      return [node.id, size] as const;
    }),
  );
  const prefix = panel.path.length ? panel.path.join("/") + "/" : "";
  const edges = graph.edges.filter(
    (edge) => measured.has(edge.source) && measured.has(edge.target),
  );
  edges.forEach((edge, index) => {
    const contract = edgeContract(report, prefix, edge);
    const ports = [edge.sourceHandle, edge.targetHandle]
      .filter(Boolean)
      .join(" → ");
    const label = options.labels ? contract?.shape.join(" × ") || ports : "";
    layout.setEdge(
      edge.source,
      edge.target,
      {
        label,
        width: label ? Math.min(280, label.length * 7 + 12) : 0,
        height: label ? 22 : 0,
        labelpos: "c",
      },
      String(index),
    );
  });
  dagre.layout(layout);
  const positions = new Map(
    graph.nodes.map((node) => {
      const box = layout.node(node.id);
      return [
        node.id,
        { x: box.x - box.width / 2, y: box.y - box.height / 2 },
      ] as const;
    }),
  );

  function port(nodeId: string, type: string, id: string, fallback: Point) {
    const point = measured.get(nodeId)?.handles[type + ":" + id];
    const pos = positions.get(nodeId);
    return point && pos
      ? { x: pos.x + point.x, y: pos.y + point.y }
      : fallback;
  }

  const routed = edges.map((edge, index): RoutedEdge => {
    const route = layout.edge(edge.source, edge.target, String(index));
    const points = route.points || [];
    if (points.length < 2) return { id: edge.id, points, label: "" };
    const first = points[0], last = points[points.length - 1];
    const start = port(edge.source, "source", edge.sourceHandle || "out", first);
    const end = port(edge.target, "target", edge.targetHandle || "a", last);
    // Keep dagre's inter-node routing, but connect to the actual rendered
    // left/right port rather than the centre of an approximate rectangle.
    const delta = 12;
    const startRail = start.x + delta;
    const endRail = end.x - delta;
    const routedPoints = options.direction === "LR"
      ? [
          start,
          { x: startRail, y: start.y },
          { x: startRail, y: first.y },
          ...points.slice(1, -1),
          { x: endRail, y: last.y },
          { x: endRail, y: end.y },
          end,
        ]
      : [
          start,
          { x: startRail, y: start.y },
          { x: startRail, y: first.y },
          first,
          ...points.slice(1, -1),
          last,
          { x: endRail, y: last.y },
          { x: endRail, y: end.y },
          end,
        ];
    return {
      id: edge.id,
      points: routedPoints,
      label: (route as { label?: string }).label || "",
      labelPosition:
        route.x !== undefined && route.y !== undefined
          ? { x: route.x, y: route.y }
          : undefined,
    };
  });

  // Show explicit shared-parameter links too. They remain visually separate
  // from tensor flow and do not add computation edges.
  const groups = new Map<string, string[]>();
  for (const node of graph.nodes)
    if (node.data.share) {
      const members = groups.get(node.data.share) || [];
      members.push(node.id);
      groups.set(node.data.share, members);
    }
  for (const members of groups.values()) {
    for (const target of members.slice(1)) {
      const source = members[0];
      const p1 = positions.get(source)!;
      const p2 = positions.get(target)!;
      const s1 = measured.get(source)!;
      const s2 = measured.get(target)!;
      const start = port(source, "source", "weights-out", {
        x: p1.x + s1.width / 2, y: p1.y,
      });
      const end = port(target, "target", "weights-in", {
        x: p2.x + s2.width / 2, y: p2.y,
      });
      const rail = Math.min(start.y, end.y) - 13;
      routed.push({
        id: "weights:" + source + ":" + target,
        points: [start, { x: start.x, y: rail }, { x: end.x, y: rail }, end],
        label: "",
      });
    }
  }
  const box = layout.graph();
  return {
    panel,
    width: Math.max(box.width || 100, Math.min(1450, panel.title.length * 8 + 85)),
    height: (box.height || 100) + HEADER,
    x: 0,
    y: 0,
    positions,
    edges: routed,
  };
}

/** Compact a genuinely linear graph into left-to-right rows. Never reorder
 * branches or invent edges. Cross-row connectors use the reserved gutter. */
function foldLinearPanel(panel: PanelLayout, sizes: Map<string, CardSize>): PanelLayout {
  const { graph } = panel.panel;
  if (graph.nodes.length < 4 || graph.edges.length !== graph.nodes.length - 1) return panel;
  const incoming = new Map(graph.nodes.map(n => [n.id, 0]));
  const outgoing = new Map<string, typeof graph.edges[number]>();
  for (const e of graph.edges) {
    if (!incoming.has(e.target) || !incoming.has(e.source) || outgoing.has(e.source)) return panel;
    incoming.set(e.target, incoming.get(e.target)! + 1);
    if (incoming.get(e.target)! > 1) return panel;
    outgoing.set(e.source, e);
  }
  const roots = graph.nodes.filter(n => incoming.get(n.id) === 0);
  if (roots.length !== 1) return panel;
  const order: string[] = [];
  let id: string | undefined = roots[0].id;
  while (id && !order.includes(id)) { order.push(id); id = outgoing.get(id)?.target; }
  if (order.length !== graph.nodes.length || id) return panel;
  const measured = new Map(graph.nodes.map(n => [n.id, sizes.get(cardKey(panel.panel, n))!]));
  const GUTTER = 52, BETWEEN = 65, ROW_GAP = 80;
  let best = panel;
  const score = (w: number, h: number) => Math.max(w / 16, (h + TITLE) / 9);
  for (let columns = 2; columns < order.length; columns++) {
    const rows = Array.from({length: Math.ceil(order.length / columns)}, (_, i) => order.slice(i * columns, (i + 1) * columns));
    const widths = rows.map(row => row.reduce((sum, n) => sum + measured.get(n)!.width, 0) + BETWEEN * (row.length - 1));
    const heights = rows.map(row => Math.max(...row.map(n => measured.get(n)!.height)));
    const width = Math.max(...widths) + 2 * GUTTER;
    const height = heights.reduce((a,b) => a+b, 0) + ROW_GAP * (rows.length-1) + 2*MARGIN + HEADER;
    if (score(width,height) >= score(best.width,best.height)) continue;
    const positions = new Map<string, Point>(), rowOf = new Map<string, number>(), tops: number[] = [];
    let top = MARGIN;
    rows.forEach((row, i) => {
      tops.push(top);
      let x = GUTTER + (width - 2*GUTTER - widths[i])/2;
      for (const n of row) {
        const s = measured.get(n)!;
        positions.set(n, {x, y: top + (heights[i]-s.height)/2});
        rowOf.set(n,i); x += s.width + BETWEEN;
      }
      top += heights[i] + ROW_GAP;
    });
    const edges: RoutedEdge[] = graph.edges.map(e => {
      const a = positions.get(e.source)!, b = positions.get(e.target)!;
      const sa = measured.get(e.source)!, sb = measured.get(e.target)!;
      const ha = sa.handles["source:"+(e.sourceHandle || "out")] || {x:sa.width,y:sa.height/2};
      const hb = sb.handles["target:"+(e.targetHandle || "a")] || {x:0,y:sb.height/2};
      const start = {x:a.x+ha.x,y:a.y+ha.y}, end={x:b.x+hb.x,y:b.y+hb.y};
      const r = rowOf.get(e.source)!;
      const cross = r !== rowOf.get(e.target);
      const mid = (start.x+end.x)/2;
      const rail = tops[r]+heights[r]+ROW_GAP/2;
      const points = cross ? [start,{x:width-GUTTER/2,y:start.y},{x:width-GUTTER/2,y:rail},{x:GUTTER/2,y:rail},{x:GUTTER/2,y:end.y},end]
        : [start,{x:mid,y:start.y},{x:mid,y:end.y},end];
      return {id:e.id, points, label:panel.edges.find(x=>x.id===e.id)?.label || "", labelPosition:cross?{x:width/2,y:rail}:{x:mid,y:(start.y+end.y)/2}};
    });
    const groups = new Map<string,string[]>();
    for (const n of graph.nodes) if(n.data.share) {
      const members = groups.get(n.data.share) || []; members.push(n.id); groups.set(n.data.share,members);
    }
    // Draw ties on the top gutter of each row. Use a separate outside rail
    // for ties that span rows, preserving the original weight edge semantics.
    for(const members of groups.values()) for(const target of members.slice(1)) {
      const source=members[0], a=positions.get(source)!, b=positions.get(target)!;
      const sa=measured.get(source)!, sb=measured.get(target)!;
      const ha=sa.handles["source:weights-out"] || {x:sa.width/2,y:0};
      const hb=sb.handles["target:weights-in"] || {x:sb.width/2,y:0};
      const start={x:a.x+ha.x,y:a.y+ha.y}, end={x:b.x+hb.x,y:b.y+hb.y};
      const r=rowOf.get(source)!, t=rowOf.get(target)!;
      const ar=tops[r]-12, br=tops[t]-12;
      const railX=width-10;
      const points=r===t ? [start,{x:start.x,y:ar},{x:end.x,y:ar},end]
        : [start,{x:start.x,y:ar},{x:railX,y:ar},{x:railX,y:br},{x:end.x,y:br},end];
      edges.push({id:`weights:${source}:${target}`,points,label:"",labelPosition:undefined});
    }
    best = {...panel,width,height,positions,edges};
  }
  return best;
}

export function layoutArchitecture(
  panels: Panel[],
  sizes: Map<string, CardSize>,
  options: ArchitectureExportOptions,
  report: ValidationReport | null,
): ArchitectureLayout {
  let arranged = panels.map((panel) => layoutPanel(panel, sizes, options, report));
  const slide = options.format === "slide";
  if (slide && arranged.length === 1 && options.direction === "LR")
    arranged = [foldLinearPanel(arranged[0], sizes)];
  const widest = Math.max(900, ...arranged.map(p => p.width));
  // Try row widths for detail panels, picking the arrangement that fits a 16:9
  // canvas with the least downscaling. The model root stays first.
  const pack = (usableWidth: number) => {
    const items = arranged.map(p => ({...p}));
    items[0].x = GAP; items[0].y = TITLE;
    let x = 0, y = TITLE + items[0].height + GAP, rowHeight = 0;
    for (const p of items.slice(1)) {
      if (x && x + p.width > usableWidth) { y += rowHeight + GAP; x = 0; rowHeight = 0; }
      p.x = x + GAP; p.y = y; x += p.width + GAP; rowHeight = Math.max(rowHeight,p.height);
    }
    const width = Math.ceil(usableWidth + 2*GAP);
    const height = Math.ceil(Math.max(TITLE+items[0].height, y+rowHeight)+GAP);
    return {items,width,height};
  };
  let packed = pack(widest);
  let headingX = GAP, headingY = 18;
  if (slide) {
    const candidates = new Set([widest]);
    for (let i=1;i<arranged.length;i++) {
      let w=0;
      for (let j=i;j<arranged.length;j++) { w += arranged[j].width+(j===i?0:GAP); candidates.add(Math.max(widest,w)); }
    }
    const fit = (p: typeof packed) => Math.ceil(Math.max(p.width/16,p.height/9));
    for (const w of candidates) { const p=pack(w); if(fit(p)<fit(packed)) packed=p; }
    const unit=fit(packed);
    const dx=Math.floor((16*unit-packed.width)/2), dy=Math.floor((9*unit-packed.height)/2);
    // Keep heading and content in the same coordinate system; only panel padding changes.
    for (const p of packed.items) { p.x+=dx; p.y+=dy; }
    headingX += dx; headingY += dy;
    packed.width=16*unit; packed.height=9*unit;
  }

  return {
    width: packed.width,
    height: packed.height,
    panels: packed.items,
    headingX, headingY,
    nodes: panels.reduce((sum, p) => sum + p.graph.nodes.length, 0),
  };
}

export const panelHeaderHeight = HEADER;
