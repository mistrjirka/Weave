import { useLayoutEffect, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { elementToSVG } from "dom-to-svg";
import { outlineArchitectureText } from "./architectureText";
import type { Project, ValidationReport } from "../types";
import { graphVariableScope } from "../graphVariables";
import { parameterGroups, presentNodes } from "../graphPresentation";
import { ArchitectureCard } from "./ArchitectureNode";
import {
  cardKey,
  collectArchitecturePanels,
  layoutArchitecture,
  panelHeaderHeight,
  type ArchitectureExportOptions,
  type ArchitectureLayout,
  type ArchitectureSvgResult,
  type CardSize,
  type Point,
} from "./architectureSvg";

type Props = {
  project: Project;
  options: ArchitectureExportOptions;
  report: ValidationReport | null;
  onResult: (result: ArchitectureSvgResult | null, error: string) => void;
};

const SVG_NS = "http://www.w3.org/2000/svg";

/** Remove external resources from the portable vector document. Font family
 * names remain editable; do not bundle font files or depend on a web server. */
export async function captureArchitectureSvg(element: HTMLElement, textMode: ArchitectureExportOptions["textMode"] = "outline") {
  const doc = elementToSVG(element, { keepLinks: false });
  const root = doc.documentElement;
  root.querySelectorAll("style, script, foreignObject").forEach((n) => n.remove());
  for (const comment of Array.from(root.childNodes))
    if (comment.nodeType === Node.COMMENT_NODE) comment.remove();
  for (const el of [root, ...Array.from(root.querySelectorAll("*"))]) {
    for (const attr of Array.from(el.attributes)) {
      if (/^on/i.test(attr.name)) el.removeAttribute(attr.name);
      if ((attr.localName === "href" || attr.localName === "src") &&
          !attr.value.startsWith("#") && !attr.value.startsWith("data:"))
        el.removeAttribute(attr.name);
      // Older SVG renderers do not understand CSS color(srgb ...).
      const rgb = attr.value.match(/^color\(srgb\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)(?:\s*\/\s*([\d.]+))?\)$/);
      if (rgb) {
        const c = rgb.slice(1, 4).map((v) => Math.round(Number(v) * 255));
        el.setAttribute(attr.name, rgb[4] === undefined
          ? "rgb(" + c.join(",") + ")"
          : "rgba(" + c.join(",") + "," + rgb[4] + ")");
      }
    }
  }
  const title = doc.createElementNS(SVG_NS, "title");
  title.textContent = element.getAttribute("aria-label") || "Weave architecture";
  root.prepend(title);
  const fallback = textMode === "outline" ? await outlineArchitectureText(doc) : 0;
  return {svg: new XMLSerializer().serializeToString(doc), fallback};
}

function arrow(points: Point[]) {
  const last = points.at(-1);
  if (!last) return "";
  const previous = [...points].reverse().find(
    (p) => Math.hypot(last.x - p.x, last.y - p.y) > 0.1,
  );
  if (!previous) return "";
  const d = Math.hypot(last.x - previous.x, last.y - previous.y);
  const x = (last.x - previous.x) / d, y = (last.y - previous.y) / d;
  return [
    last,
    { x: last.x - x * 7 - y * 3, y: last.y - y * 7 + x * 3 },
    { x: last.x - x * 7 + y * 3, y: last.y - y * 7 - x * 3 },
  ].map((p) => p.x + "," + p.y).join(" ");
}

export function ArchitectureExportSurface({ project, options, report, onResult }: Props) {
  const root = useRef<HTMLDivElement>(null);
  const prepared = useMemo(() => {
    try {
      const { panels } = collectArchitecturePanels(project, options);
      const groups = parameterGroups(project);
      return {
        panels: panels.map((panel) => ({
          ...panel,
          display: presentNodes(panel.graph, {
            report,
            prefix: panel.path.length ? panel.path.join("/") + "/" : "",
            groups,
            selection: null,
            onOpen: () => {},
            variables: graphVariableScope(project, panel.path).bindings,
          }),
        })),
        error: "",
      };
    } catch (e) {
      return { panels: [], error: String(e) };
    }
  }, [project, options, report]);
  const [layout, setLayout] = useState<ArchitectureLayout | null>(null);
  // Measure the real HTML cards with all fonts and internal diagrams loaded.
  // An off-screen, unscaled surface avoids the editor zoom/viewport.
  useLayoutEffect(() => {
    let cancelled = false;
    let frame = 0;
    setLayout(null);
    onResult(null, prepared.error);
    if (prepared.error) return;
    void document.fonts.ready.then(() => {
      if (cancelled) return;
      frame = requestAnimationFrame(() => {
        if (cancelled || !root.current) return;
        try {
          const sizes = new Map<string, CardSize>();
          root.current.querySelectorAll<HTMLElement>("[data-export-card]").forEach((el) => {
            const rect = el.getBoundingClientRect();
            const handles: CardSize["handles"] = {};
            el.querySelectorAll<HTMLElement>("[data-export-handle]").forEach((handle) => {
              const r = handle.getBoundingClientRect();
              handles[handle.dataset.exportHandleType + ":" + handle.dataset.exportHandle] = {
                x: r.x + r.width / 2 - rect.x,
                y: r.y + r.height / 2 - rect.y,
              };
            });
            sizes.set(el.dataset.exportCard!, { width: rect.width, height: rect.height, handles });
          });
          setLayout(layoutArchitecture(prepared.panels, sizes, options, report));
        } catch (e) {
          onResult(null, String(e));
        }
      });
    });
    return () => { cancelled = true; cancelAnimationFrame(frame); };
  }, [prepared, options, report, onResult]);

  useLayoutEffect(() => {
    if (!layout) return;
    let cancelled = false;
    const frame = requestAnimationFrame(async () => {
      if (!root.current) return;
      try {
        const {svg, fallback} = await captureArchitectureSvg(root.current, options.textMode);
        if (cancelled) return;
        onResult({ svg, fallback, width: layout.width, height: layout.height,
          panels: layout.panels.length, nodes: layout.nodes }, "");
      } catch (e) {
        if (!cancelled) onResult(null, String(e));
      }
    });
    return () => { cancelled = true; cancelAnimationFrame(frame); };
  }, [layout, onResult, options.textMode]);

  return createPortal(
    <div className="architecture-capture-stage" data-theme={options.theme} aria-hidden="true">
      <div className="architecture-export-document" ref={root}
        aria-label={project.name + " architecture"}
        data-testid="architecture-export-document"
        style={{ width: layout?.width ?? 1200, height: layout?.height ?? 600 }}>
        <div className="architecture-document-heading" style={{left:layout?.headingX,top:layout?.headingY}}>
          <h1>{project.name}</h1>
          <div>{layout?.nodes ?? 0} displayed nodes · depth {options.depth}
            {report?.valid ? " · " + report.parameters.toLocaleString("en-US") + " parameters" : ""}</div>
        </div>
        {prepared.panels.map((panel, i) => {
          const placement = layout?.panels[i];
          return (
            <section key={JSON.stringify(panel.path)} className="architecture-document-panel"
              style={{ left: placement?.x ?? 0, top: placement?.y ?? 0,
                width: placement?.width ?? 900, height: placement?.height ?? 400 }}>
              <header className="architecture-panel-heading"><span>{panel.number}</span>{panel.title}</header>
              <svg className="architecture-document-edges" xmlns={SVG_NS}
                width={placement?.width ?? 900}
                height={(placement?.height ?? 400) - panelHeaderHeight}
                style={{ top: panelHeaderHeight }}>
                {placement?.edges.map((edge) => {
                  const isWeight = edge.id.startsWith("weights:");
                  const stroke = isWeight ? "var(--graph-weight-edge, #8b75ad)" : "var(--graph-edge, #899985)";
                  return (
                    <g key={edge.id}>
                      <polyline points={edge.points.map((p) => p.x + "," + p.y).join(" ")}
                        stroke={stroke} strokeWidth={1.6} strokeDasharray={isWeight ? "5 4" : undefined}
                        strokeLinejoin="round" fill="none" />
                      {!isWeight && <polygon points={arrow(edge.points)} fill={stroke}/>}
                      {edge.label && edge.labelPosition && (
                        <g transform={"translate(" + edge.labelPosition.x + " " + edge.labelPosition.y + ")"}>
                          <rect x={-Math.min(135, edge.label.length * 3.5 + 6)} y={-9} rx={4}
                            width={Math.min(270, edge.label.length * 7 + 12)} height={18}
                            fill="var(--theme-raised, #fff)" />
                          <text textAnchor="middle" y={4} fontSize={10} fill="var(--theme-green-text, #3c4d36)">{edge.label}</text>
                        </g>
                      )}
                    </g>
                  );
                })}
              </svg>
              {panel.display.map((node) => {
                const pos = placement?.positions.get(node.id);
                return (
                  <div className="architecture-export-capture-card" key={node.id}
                    data-export-card={cardKey(panel, node)}
                    style={{ left: pos?.x ?? 0, top: (pos?.y ?? 0) + panelHeaderHeight }}>
                    <ArchitectureCard id={node.id} data={node.data} interactive={false}
                      detailPanel={panel.children.get(node.id)} />
                  </div>
                );
              })}
            </section>
          );
        })}
      </div>
    </div>, document.body);
}
