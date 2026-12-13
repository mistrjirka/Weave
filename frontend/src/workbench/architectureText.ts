import type { Font } from "fontkit";

const NS = "http://www.w3.org/2000/svg";
// The two existing, locally served Weave fonts. Only glyph geometry is
// exported, not font files or external URLs.
let fontsPromise: Promise<Font[]> | undefined;
function loadFonts() {
  return fontsPromise ??= (async () => {
    const {create} = await import("fontkit");
    return Promise.all([0,7].map(async id => {
      const response = await fetch(`${import.meta.env.BASE_URL}fonts/font-${id}.woff2`);
      if (!response.ok) throw new Error("Unable to load architecture export font");
      const data = new Uint8Array(await response.arrayBuffer());
      const font = create(data as unknown as Parameters<typeof create>[0]);
      if (!("layout" in font)) throw new Error("Expected a single export font");
      return font;
    }));
  })().catch(e => {fontsPromise = undefined; throw e;});
}

// Common math and editor icons outside Weave's Latin webfont subset.
// Coordinates are in a 1000-unit em, with positive y above the baseline.
const symbols: Record<string, string> = {
  "→": "M100 350H790M570 570L790 350 570 130",
  "←": "M790 350H100M320 570L100 350 320 130",
  "↷": "M100 180V380Q100 690 390 690Q700 690 700 370V190M480 390L700 190 900 390",
  "γ": "M65 510Q220 570 290 290L405 -170M290 290L540 510",
  "θ": "M290 710C55 710 15 0 290 0C565 0 605 710 290 710ZM92 355H490",
  "⛓": "M230 270L100 400Q10 490 100 580L230 710Q320 800 410 710L540 580M460 420L590 550Q680 640 770 550L900 420Q990 330 900 240L770 110Q680 20 590 110L460 240M310 520L680 150",
  "✎": "M110 100L150 330 650 830 850 630 350 130ZM150 330L350 130M590 770L790 570",
};

/** Turn text runs into simple filled paths, removing renderer-dependent
 * tspan/textLength and baseline handling. Preserve the original paint order,
 * ancestor transforms, masks and measured text width. Unsupported Unicode is
 * kept as ordinary SVG text rather than silently deleting it. */
export async function outlineArchitectureText(doc: XMLDocument) {
  const fonts = await loadFonts();
  const variants = new Map<string,Font>();
  const ctx = document.createElement("canvas").getContext("2d")!;
  let fallback = 0;
  const texts = Array.from(doc.querySelectorAll("text"));
  for (const text of texts) {
    const family = text.getAttribute("font-family") || "sans-serif";
    const weight = Number(text.getAttribute("font-weight")) || 400;
    const size = parseFloat(text.getAttribute("font-size") || "12");
    const style = text.getAttribute("font-style") || "normal";
    if (!Number.isFinite(size) || size <= 0) continue;
    const face = family.includes("Manrope") ? 1 : 0;
    const key = `${face}:${weight}`;
    if (!variants.has(key)) {
      const font = fonts[face], axis = font.variationAxes.wght;
      variants.set(key, axis ? font.getVariation({wght:Math.max(axis.min,Math.min(axis.max,weight))}) : font);
    }
    const font = variants.get(key)!;
    ctx.font = `${style} ${weight} ${size}px ${family}`;
    const group = doc.createElementNS(NS,"g");
    for (const attr of Array.from(text.attributes)) {
      if (["id","transform","opacity","mask","clip-path","fill","fill-opacity","stroke","stroke-opacity","stroke-width","color","class"].includes(attr.name)) group.setAttribute(attr.name,attr.value);
    }
    group.setAttribute("aria-label",text.textContent || "");
    const spans = Array.from(text.querySelectorAll("tspan"));
    const runs = spans.length ? spans : [text];
    let x = parseFloat(text.getAttribute("x") || "0"), y = parseFloat(text.getAttribute("y") || "0");
    for (const run of runs) {
      const label = run.textContent || "";
      if (!label) continue;
      x = parseFloat(run.getAttribute("x") || String(x));
      y = parseFloat(run.getAttribute("y") || String(y));
      const metric = ctx.measureText(label);
      const requested = parseFloat(run.getAttribute("textLength") || text.getAttribute("textLength") || "");
      const width = Number.isFinite(requested) && requested > 0 ? requested : metric.width;
      const anchor = run.getAttribute("text-anchor") || text.getAttribute("text-anchor") || "start";
      const left = x - (anchor === "middle" ? width/2 : anchor === "end" ? width : 0);
      const baseline = (run.getAttribute("dominant-baseline") || text.getAttribute("dominant-baseline")) === "text-after-edge" ? y - (metric.fontBoundingBoxDescent || size*0.22) : y;
      // Each supported span is shaped as a run for correct kerning. Split only
      // at a missing glyph; fallback icons still get their measured width.
      const chunks: {value:string; supported:boolean}[] = [];
      for (const char of label) {
        const supported = font.hasGlyphForCodePoint(char.codePointAt(0)!);
        if (supported && chunks.at(-1)?.supported) chunks.at(-1)!.value += char;
        else chunks.push({value:char,supported});
      }
      const pieces = chunks.map(c => {
        const shaped = c.supported ? font.layout(c.value) : null;
        const natural = shaped ? shaped.positions.reduce((sum,p)=>sum+p.xAdvance,0)*size/font.unitsPerEm : ctx.measureText(c.value).width;
        return {...c,shaped,natural};
      });
      const naturalWidth = pieces.reduce((sum,p)=>sum+p.natural,0);
      const fit = naturalWidth > 0 ? width/naturalWidth : 1;
      let cursor = left;
      for (const piece of pieces) {
        if (piece.shaped) {
          let advance = 0;
          const unit = size/font.unitsPerEm;
          piece.shaped.glyphs.forEach((glyph,i) => {
            const pos = piece.shaped!.positions[i];
            const d = glyph.path.toSVG();
            if (d) {
              const path = doc.createElementNS(NS,"path");
              path.setAttribute("d",d);
              path.setAttribute("transform",`translate(${cursor+(advance+pos.xOffset)*unit*fit} ${baseline-pos.yOffset*unit}) scale(${unit*fit} ${-unit})`);
              if (run.hasAttribute("fill")) path.setAttribute("fill",run.getAttribute("fill")!);
              group.append(path);
            }
            advance += pos.xAdvance;
          });
        } else if (symbols[piece.value]) {
          const path = doc.createElementNS(NS,"path");
          path.setAttribute("d",symbols[piece.value]);
          path.setAttribute("transform",`translate(${cursor} ${baseline}) scale(${piece.natural*fit/1000} ${-size/1000})`);
          path.setAttribute("fill","none");
          path.setAttribute("stroke",run.getAttribute("fill") || text.getAttribute("fill") || "currentColor");
          path.setAttribute("stroke-width","65");path.setAttribute("stroke-linecap","round");path.setAttribute("stroke-linejoin","round");
          group.append(path);
        } else {
          fallback++;
          const t=doc.createElementNS(NS,"text");
          t.textContent=piece.value;t.setAttribute("x",String(cursor));t.setAttribute("y",String(baseline));
          t.setAttribute("font-family",family);t.setAttribute("font-size",String(size));t.setAttribute("font-weight",String(weight));
          group.append(t);
        }
        cursor += piece.natural*fit;
      }
      x += width;
    }
    text.replaceWith(group);
  }
  return fallback;
}
