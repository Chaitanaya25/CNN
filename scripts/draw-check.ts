// Draws simple stroke-font digits at a few brush widths and aspect ratios, the way the
// Draw tab would, and checks that prep + CNN read them. A rough regression test, not a benchmark.
import { readFileSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { DigitCnn, argmax, type DigitCnnJson } from "../lib/digitCnn";
import { prepareGray } from "../lib/imagePrep";

const cnn = new DigitCnn(JSON.parse(readFileSync(resolve(__dirname, "../public/models/digit_cnn.json"), "utf8")) as DigitCnnJson);
type P = [number, number];
const arc = (cx: number, cy: number, rx: number, ry: number, a0: number, a1: number, n = 24): P[] =>
  Array.from({ length: n + 1 }, (_, i) => { const a = a0 + ((a1 - a0) * i) / n; return [cx + rx * Math.cos(a), cy + ry * Math.sin(a)] as P; });
const T = Math.PI * 2;
const FONT: Record<string, P[][]> = {
  "0": [arc(.5, .5, .32, .45, 0, T)],
  "1": [[[.35, .2], [.55, .05], [.55, .95]]],
  "2": [[[.2, .25], [.35, .08], [.65, .08], [.8, .25], [.75, .45], [.2, .95], [.85, .95]]],
  "3": [[[.2, .1], [.8, .1], [.5, .45], [.8, .65], [.7, .9], [.2, .9]]],
  "4a": [[[.7, .05], [.15, .65], [.9, .65]], [[.7, .05], [.7, .95]]],
  "4b": [[[.3, .05], [.2, .6], [.8, .6]], [[.75, .05], [.75, .95]]],
  "4d": [[[.15, .02], [.25, .5], [.6, .58]], [[.72, .05], [.72, .95]]],
  "4c": [[[.25, .05], [.2, .55], [.7, .55]], [[.7, .05], [.7, .95]]],
  "5": [[[.8, .08], [.25, .08], [.2, .45], [.6, .4], [.8, .6], [.7, .9], [.2, .9]]],
  "6": [[[.7, .08], [.3, .4], [.2, .7], [.4, .95], [.75, .8], [.6, .55], [.25, .6]]],
  "7": [[[.15, .1], [.85, .1], [.4, .95]]],
  "8": [arc(.5, .27, .25, .22, 0, T), arc(.5, .72, .3, .25, 0, T)],
  "9": [arc(.5, .3, .28, .25, 0, T), [[.78, .3], [.7, .95]]],
};
function render(strokes: P[][], boxW: number, boxH: number, brush: number) {
  const S = 280, ox = (S - boxW) / 2, oy = (S - boxH) / 2;
  const g = new Float32Array(S * S).fill(251);
  const segs: [number, number, number, number][] = [];
  for (const s of strokes) for (let i = 0; i + 1 < s.length; i++)
    segs.push([ox + s[i][0] * boxW, oy + s[i][1] * boxH, ox + s[i + 1][0] * boxW, oy + s[i + 1][1] * boxH]);
  for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) {
    for (const [ax, ay, bx, by] of segs) {
      const dx = bx - ax, dy = by - ay, l2 = dx * dx + dy * dy || 1;
      const t = Math.max(0, Math.min(1, ((x - ax) * dx + (y - ay) * dy) / l2));
      if (Math.hypot(x - ax - t * dx, y - ay - t * dy) <= brush / 2) { g[y * S + x] = 22; break; }
    }
  }
  return g;
}
let ok = 0, n = 0; const bad: string[] = []; const dump: { x: number[]; y: number }[] = [];
for (const [k, strokes] of Object.entries(FONT)) {
  const want = k[0];
  for (const [bw, bh, brush] of [[110, 190, 22], [150, 190, 26], [120, 200, 14], [170, 170, 26], [90, 180, 26]]) {
    const r = prepareGray(render(strokes, bw, bh, brush), 280, 280, { flip: false, autoCrop: true });
    n++;
    if (r.ok) dump.push({ x: Array.from(r.pixels), y: Number(want) });
    const got = r.ok ? argmax(cnn.predict(r.pixels)) : -1;
    if (String(got) === want) ok++; else bad.push(`${k} ${bw}x${bh} b${brush} -> ${got}`);
  }
}
console.log(`stroke-font digits read correctly: ${ok}/${n}`);
console.log(bad.join("\n"));

if (process.env.DUMP) { writeFileSync(process.env.DUMP, JSON.stringify(dump)); }
if (process.env.SHOW) {
  for (const k of process.env.SHOW.split(",")) for (const [bw, bh, br] of [[110, 190, 22], [150, 190, 26]]) {
    const r = prepareGray(render(FONT[k], bw, bh, br), 280, 280, { flip: false, autoCrop: true });
    console.log(k, bw, "probs", Array.from(cnn.predict(r.pixels)).map((v) => (v * 100).toFixed(0)).join(" "));
    for (let y = 0; y < 8; y++) console.log(Array.from(r.pixels.slice(y * 8, y * 8 + 8)).map((v) => (v > 0.65 ? "#" : v > 0.3 ? "+" : ".")).join(""));
  }
}
