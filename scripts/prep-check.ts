// Sanity check for lib/imagePrep.ts: take the UCI test digits, blow them up into
// dark-ink-on-paper "photos" at a few sizes and shifts, push them through the
// prep pipeline and the CNN, and see how often the label survives.
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { DigitCnn, argmax, type DigitCnnJson } from "../lib/digitCnn";
import { prepareGray } from "../lib/imagePrep";

const root = resolve(__dirname, "..");
const read = (p: string) => JSON.parse(readFileSync(resolve(root, p), "utf8"));
const cnn = new DigitCnn(read("public/models/digit_cnn.json") as DigitCnnJson);
const samples: { pixels: number[][]; label: number }[] = read("public/data/digit_samples.json");

function photo(px: number[][], scale: number, padX: number, padY: number, dark: boolean) {
  const W = 8 * scale + padX * 2 + 20, H = 8 * scale + padY * 2 + 20;
  const g = new Float32Array(W * H).fill(dark ? 235 : 20);
  for (let y = 0; y < 8 * scale; y++) for (let x = 0; x < 8 * scale; x++) {
    // bilinear-ish smooth upscale
    const fy = (y + 0.5) / scale - 0.5, fx = (x + 0.5) / scale - 0.5;
    const y0 = Math.max(0, Math.min(6, Math.floor(fy))), x0 = Math.max(0, Math.min(6, Math.floor(fx)));
    const ty = Math.min(1, Math.max(0, fy - y0)), tx = Math.min(1, Math.max(0, fx - x0));
    const v = (px[y0][x0] * (1 - tx) + px[y0][x0 + 1] * tx) * (1 - ty) + (px[y0 + 1][x0] * (1 - tx) + px[y0 + 1][x0 + 1] * tx) * ty;
    const t = v / 16;
    g[(y + padY + 10) * W + (x + padX + 10)] = dark ? 235 - t * 215 : 20 + t * 215;
  }
  return { g, W, H };
}

let ok = 0, total = 0, direct = 0;
for (const [i, s] of samples.entries()) {
  const px = new Float32Array(64);
  for (let y = 0; y < 8; y++) for (let x = 0; x < 8; x++) px[y * 8 + x] = s.pixels[y][x] / 16;
  if (argmax(cnn.predict(px)) === s.label) direct++;
  const cfg = [[24, 30, 10, true], [40, 5, 60, true], [16, 0, 0, false]][i % 3] as [number, number, number, boolean];
  const { g, W, H } = photo(s.pixels, cfg[0], cfg[1], cfg[2], cfg[3]);
  const r = prepareGray(g, W, H, { flip: false, autoCrop: true });
  total++;
  if (r.ok && argmax(cnn.predict(r.pixels)) === s.label) ok++;
}
console.log(`direct (no prep): ${direct}/${total}`);
console.log(`through prep (dark ink on paper / light on dark, shifted, scaled): ${ok}/${total} = ${(100 * ok / total).toFixed(1)}%`);
