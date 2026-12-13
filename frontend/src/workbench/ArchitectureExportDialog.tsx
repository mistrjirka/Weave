import { useCallback, useEffect, useMemo, useState } from "react";
import { createPortal } from "react-dom";
import { Download, X } from "lucide-react";
import { Dialog } from "../ui";
import type { Project, ValidationReport } from "../types";
import { graphAt, download } from "./document";
import { maximumArchitectureDepth, type ArchitectureSvgResult } from "./architectureSvg";
import { ArchitectureExportSurface } from "./ArchitectureExportSurface";
import "./architectureExport.css";

export function ArchitectureExportDialog({
  project, path, selection, report, onClose,
}: {
  project: Project;
  path: string[];
  selection: string | null;
  report: ValidationReport | null;
  onClose: () => void;
}) {
  const selected = graphAt(project, path).nodes.find((node) => node.id === selection);
  const [scope, setScope] = useState<"current" | "root" | "selected">("current");
  const [depth, setDepth] = useState(0);
  const [direction, setDirection] = useState<"LR" | "TB">("LR");
  const [theme, setTheme] = useState<"light" | "dark" | "black">(
    document.documentElement.dataset.theme === "black" ? "black" : document.documentElement.dataset.theme === "light" ? "light" : "dark",
  );
  const [labels, setLabels] = useState(false);
  const [format, setFormat] = useState<"natural" | "slide">("natural");
  const [textMode, setTextMode] = useState<"outline" | "editable">("outline");
  const selectedPath = useMemo(() => scope === "root" ? [] :
    scope === "selected" && selected?.data.body ? [...path, selected.id] : path,
    [scope, path, selected]);
  const maxDepth = maximumArchitectureDepth(graphAt(project, selectedPath));
  const displayDepth = Math.min(depth, maxDepth);
  const options = useMemo(() => ({
    path: selectedPath, depth: displayDepth, direction, theme, labels, format, textMode,
  }), [selectedPath, displayDepth, direction, theme, labels, format, textMode]);
  const [result, setResult] = useState<{export: ArchitectureSvgResult | null; error: string}>({export: null, error: ""});
  const onResult = useCallback((value: ArchitectureSvgResult | null, error: string) => {
    setResult({ export: value, error });
  }, []);
  const [nativeSize, setNativeSize] = useState(false);
  const [pngBusy, setPngBusy] = useState(false);
  const [url, setUrl] = useState("");
  useEffect(() => {
    if (!result.export) {
      setUrl("");
      return;
    }
    const next = URL.createObjectURL(new Blob([result.export.svg], { type: "image/svg+xml" }));
    setUrl(next);
    return () => URL.revokeObjectURL(next);
  }, [result]);
  function filename() {
    return (project.name.replace(/[^\p{L}\p{N}._-]+/gu, "-") || "architecture") + "-architecture-depth-" + displayDepth + (format === "slide" ? "-16x9" : "") + (textMode === "editable" ? "-editable" : "");
  }
  function save() {
    if (!result.export) return;
    download(filename() + ".svg",
      result.export.svg, "image/svg+xml;charset=utf-8");
  }
  async function savePng() {
    if (!result.export || pngBusy) return;
    setPngBusy(true);
    try {
      const image = new Image();
      const svgUrl = URL.createObjectURL(new Blob([result.export.svg], {type: "image/svg+xml"}));
      try {
        image.src = svgUrl;
        await image.decode();
        const {width, height} = result.export;
        const scale = Math.min(3, 16000 / Math.max(width, height), Math.sqrt(64_000_000 / (width * height)));
        const canvas = document.createElement("canvas");
        canvas.width = format === "slide" ? 3840 : Math.ceil(width * scale);
        canvas.height = format === "slide" ? 2160 : Math.ceil(height * scale);
        const context = canvas.getContext("2d");
        if (!context) throw new Error("Unable to create PNG canvas.");
        context.drawImage(image, 0, 0, canvas.width, canvas.height);
        const blob = await new Promise<Blob>((resolve, reject) =>
          canvas.toBlob((b) => b ? resolve(b) : reject(new Error("PNG export failed.")), "image/png"));
        download(filename() + ".png", blob);
      } finally {
        URL.revokeObjectURL(svgUrl);
      }
    } catch (e) {
      setResult((previous) => ({...previous, error: String(e)}));
    } finally {
      setPngBusy(false);
    }
  }
  return createPortal(
    <Dialog label="Export architecture" className="architecture-export-dialog" onClose={onClose}>
      <header className="architecture-export-heading">
        <h2>Export architecture</h2>
        <button className="modal-close" aria-label="Close dialog" onClick={onClose}><X size={18}/></button>
      </header>
      <p>Exports the real Weave cards, including their diagrams. Depth adds numbered detail panels. Use portable outlines for slides without depending on installed fonts.</p>
      <ArchitectureExportSurface project={project} options={options} report={report} onResult={onResult} />
      <div className="architecture-export-options">
        <label>Scope
          <select value={scope} onChange={(e) => setScope(e.target.value as typeof scope)}>
            <option value="current">Current graph</option>
            <option value="root">Full model</option>
            {selected?.data.body && <option value="selected">Selected block: {selected.data.label}</option>}
          </select>
        </label>
        <label>Depth: {displayDepth}
          <input type="range" min={0} max={Math.max(1, maxDepth)} step={1}
            value={displayDepth} disabled={!maxDepth}
            onChange={(e) => setDepth(Number(e.target.value))} aria-label="Architecture depth"/>
          <small>{maxDepth ? "0 = overview; higher = nested graphs" : "No nested graphs in this scope"}</small>
        </label>
        <label>Direction
          <select value={direction} onChange={(e) => setDirection(e.target.value as typeof direction)}>
            <option value="LR">Left to right</option>
            <option value="TB">Top to bottom</option>
          </select>
        </label>
        <label>Canvas
          <select value={format} onChange={(e) => setFormat(e.target.value as typeof format)}>
            <option value="natural">Natural size</option>
            <option value="slide">Presentation 16:9</option>
          </select>
        </label>
        <label>SVG labels
          <select value={textMode} onChange={(e) => setTextMode(e.target.value as typeof textMode)}>
            <option value="outline">Portable outlines</option>
            <option value="editable">Editable text</option>
          </select>
        </label>
        <label>Theme
          <select value={theme} onChange={(e) => setTheme(e.target.value as typeof theme)}>
            <option value="light">Light</option>
            <option value="dark">Dark</option>
            <option value="black">Black</option>
          </select>
        </label>
        <label className="architecture-export-check">
          <input type="checkbox" checked={labels} onChange={(e) => setLabels(e.target.checked)}/>
          Edge labels
        </label>
      </div>
      <div className={"architecture-export-preview" + (nativeSize ? " native-size" : "")} aria-label="Architecture preview">
        {result.error ? <p role="alert">{result.error}</p> :
          url ? <img src={url} alt="Preview of the exported architecture"/> : <p>Rendering architecture…</p>}
      </div>
      <footer className="architecture-export-footer">
        <small>{result.export ? result.export.nodes + " nodes · " + result.export.panels +
          " graph panels · " + result.export.width + " × " + result.export.height + (result.export.fallback ? ` · ${result.export.fallback} unsupported characters kept as text` : "") : "Reduce the export scope or depth."}</small>
        <div className="architecture-export-buttons">
          <button className="subtle-button" onClick={() => setNativeSize(!nativeSize)}>{nativeSize ? "Fit preview" : "100% preview"}</button>
          <button className="subtle-button" disabled={!result.export || pngBusy} onClick={() => void savePng()}>{pngBusy ? "Rendering…" : "High-res PNG"}</button>
          <button className="export-button" disabled={!result.export} onClick={save}><Download size={15}/> Download SVG</button>
        </div>
      </footer>
    </Dialog>, document.body);
}
