"use client";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { argmax, type DigitCnn } from "@/lib/digitCnn";
import { prepareCanvas, toCanvas, type PrepResult } from "@/lib/imagePrep";
import { loadCnn, loadDigitSamples, type DigitSample } from "@/lib/models";
import { DrawPad } from "./DrawPad";
import { PixelGrid } from "./PixelGrid";
import { ProbBars } from "./ProbBars";
import { Tabs } from "./Tabs";

type Source =
  | { kind: "image"; canvas: HTMLCanvasElement; name: string }
  | { kind: "draw"; canvas: HTMLCanvasElement }
  | { kind: "sample"; sample: DigitSample };

interface Outcome {
  probs: Float32Array;
  pixels: Float32Array;
  prep: PrepResult | null;
  source: Source;
}

const MAX_BYTES = 10 * 1024 * 1024;
const CONFIDENT = 0.6;
const TABS = [
  { id: "upload", label: "Upload" },
  { id: "draw", label: "Draw" },
  { id: "dataset", label: "Dataset" },
];

function mulberry32(a: number) {
  return () => {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

async function decodeFile(file: File): Promise<HTMLCanvasElement> {
  if (typeof createImageBitmap === "function") {
    try {
      const bmp = await createImageBitmap(file);
      const c = toCanvas(bmp, bmp.width, bmp.height);
      bmp.close();
      return c;
    } catch { /* fall through to <img> */ }
  }
  const url = URL.createObjectURL(file);
  try {
    const img = await new Promise<HTMLImageElement>((ok, no) => {
      const i = new Image();
      i.onload = () => ok(i);
      i.onerror = () => no(new Error("decode"));
      i.src = url;
    });
    return toCanvas(img, img.naturalWidth, img.naturalHeight);
  } finally {
    URL.revokeObjectURL(url);
  }
}

function SourcePreview({ source }: { source: Source }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const canvas = source.kind === "sample" ? null : source.canvas;
  useEffect(() => {
    const c = ref.current;
    if (!c || !canvas) return;
    c.width = canvas.width; c.height = canvas.height;
    c.getContext("2d")!.drawImage(canvas, 0, 0);
  }, [canvas]);
  if (source.kind === "sample") {
    return <PixelGrid pixels={source.sample.pixels.flat().map((v) => v / 16)} variant="print"
      className="pixelated h-full w-full" title="Original dataset sample" />;
  }
  return <canvas ref={ref} role="img" aria-label="Your original picture" className="h-full w-full bg-card object-contain" />;
}

export function DigitReader() {
  const [tab, setTab] = useState("upload");
  const [source, setSource] = useState<Source | null>(null);
  const [flip, setFlip] = useState(false);
  const [autoCrop, setAutoCrop] = useState(true);
  const [outcome, setOutcome] = useState<Outcome | null>(null);
  const [phase, setPhase] = useState<"idle" | "loading" | "error">("idle");
  const [message, setMessage] = useState("");
  const [inputError, setInputError] = useState("");
  const [dragging, setDragging] = useState(false);

  const [samples, setSamples] = useState<DigitSample[] | null>(null);
  const [samplesErr, setSamplesErr] = useState("");
  const [filter, setFilter] = useState<number | "all">("all");
  const [seed, setSeed] = useState(7);

  const cnnRef = useRef<DigitCnn | null>(null);
  const ticket = useRef(0);
  const fileInput = useRef<HTMLInputElement>(null);
  const resultRef = useRef<HTMLDivElement>(null);

  const run = useCallback(async (src: Source | null, flipV: boolean, cropV: boolean) => {
    const id = ++ticket.current;
    if (!src) { setOutcome(null); setPhase("idle"); return; }
    try {
      let cnn = cnnRef.current;
      if (!cnn) {
        setPhase("loading");
        cnn = await loadCnn();
        cnnRef.current = cnn;
      }
      if (id !== ticket.current) return;
      let pixels: Float32Array;
      let prep: PrepResult | null = null;
      if (src.kind === "sample") {
        pixels = Float32Array.from(src.sample.pixels.flat().map((v) => v / 16));
      } else {
        prep = prepareCanvas(src.canvas, { flip: flipV, autoCrop: cropV });
        if (!prep.ok) {
          setOutcome(null); setPhase("error"); setMessage(prep.reason ?? "Could not read that image.");
          return;
        }
        pixels = prep.pixels;
      }
      const probs = cnn.predict(pixels);
      setOutcome({ probs, pixels, prep, source: src });
      setPhase("idle");
    } catch (e) {
      if (id !== ticket.current) return;
      setOutcome(null); setPhase("error");
      setMessage(e instanceof Error ? e.message : "Something went wrong while loading the model.");
    }
  }, []);

  const choose = useCallback((src: Source | null) => {
    setSource(src);
    void run(src, flip, autoCrop);
  }, [run, flip, autoCrop]);

  const handleFile = useCallback(async (file: File | undefined | null) => {
    setInputError("");
    if (!file) return;
    if (!file.type.startsWith("image/")) {
      setInputError("That file is not an image. Try a JPG, PNG or WebP picture.");
      return;
    }
    if (file.size > MAX_BYTES) {
      setInputError(`That image is ${(file.size / 1048576).toFixed(1)} MB. The limit is 10 MB.`);
      return;
    }
    try {
      const canvas = await decodeFile(file);
      choose({ kind: "image", canvas, name: file.name || "pasted image" });
    } catch {
      setInputError("This browser could not open that image. HEIC photos often fail; try a JPG or PNG.");
    }
  }, [choose]);

  // paste anywhere on the page (images only; text pastes are left alone)
  useEffect(() => {
    function onPaste(e: ClipboardEvent) {
      const item = Array.from(e.clipboardData?.items ?? []).find((i) => i.type.startsWith("image/"));
      if (!item) return;
      e.preventDefault();
      setTab("upload");
      void handleFile(item.getAsFile());
    }
    window.addEventListener("paste", onPaste);
    return () => window.removeEventListener("paste", onPaste);
  }, [handleFile]);

  async function pasteButton() {
    setInputError("");
    try {
      const items = await navigator.clipboard.read();
      for (const it of items) {
        const type = it.types.find((t) => t.startsWith("image/"));
        if (type) { await handleFile(new File([await it.getType(type)], "pasted image", { type })); return; }
      }
      setInputError("There is no image on the clipboard.");
    } catch {
      setInputError("The browser blocked clipboard access. Press Ctrl+V (or Cmd+V) on this page instead.");
    }
  }

  function openDataset() {
    if (samples || samplesErr) return;
    loadDigitSamples().then(setSamples).catch((e: Error) => setSamplesErr(e.message));
  }

  function changeTab(id: string) {
    setTab(id);
    if (id === "dataset") openDataset();
  }

  const visible = useMemo(() => {
    if (!samples) return [];
    const pool = samples.filter((s) => filter === "all" || s.label === filter);
    const rnd = mulberry32(seed);
    const a = pool.slice();
    for (let i = a.length - 1; i > 0; i--) {
      const j = Math.floor(rnd() * (i + 1));
      [a[i], a[j]] = [a[j], a[i]];
    }
    return a.slice(0, 24);
  }, [samples, filter, seed]);

  // on a phone the result sits below the input; bring it into view when a new reading lands
  useEffect(() => {
    const el = resultRef.current;
    if (!outcome || !el) return;
    const r = el.getBoundingClientRect();
    if (r.top > window.innerHeight * 0.6) {
      const calm = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
      el.scrollIntoView({ behavior: calm ? "auto" : "smooth", block: "start" });
    }
  }, [outcome]);

  const best = outcome ? argmax(outcome.probs) : -1;
  const conf = outcome ? outcome.probs[best] : 0;
  const sure = conf >= CONFIDENT;
  const top3 = outcome
    ? Array.from(outcome.probs).map((p, d) => ({ d, p })).sort((a, b) => b.p - a.p).slice(0, 3)
    : [];
  const isSample = source?.kind === "sample";
  const sampleTruth = outcome?.source.kind === "sample" ? outcome.source.sample : null;

  return (
    <div className="@container">
      <div className="grid gap-8 @2xl:grid-cols-[minmax(0,5fr)_minmax(0,6fr)] @2xl:gap-10">
        {/* ---------- input ---------- */}
        <div>
          <Tabs tabs={TABS} value={tab} onChange={changeTab} label="Where the digit comes from" idPrefix="dr" />

          <div id="dr-panel-upload" role="tabpanel" aria-labelledby="dr-tab-upload" hidden={tab !== "upload"} className="pt-5">
            <div
              onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
              onDragLeave={() => setDragging(false)}
              onDrop={(e) => { e.preventDefault(); setDragging(false); void handleFile(e.dataTransfer.files[0]); }}
              className={`border border-dashed px-5 py-8 text-center transition-colors ${dragging ? "border-ink bg-wash" : "border-rule-strong"}`}
            >
              <p className="font-serif text-xl">Drop a picture of a digit here</p>
              <p className="mt-1 text-sm text-mute">JPG, PNG or WebP, up to 10 MB. Dark ink on white paper works best.</p>
              <div className="mt-5 flex flex-wrap justify-center gap-2">
                <button type="button" className="btn btn-primary" onClick={() => fileInput.current?.click()}>
                  Choose from gallery
                </button>
                <button type="button" className="btn" onClick={pasteButton}>Paste from clipboard</button>
              </div>
              <input
                ref={fileInput} type="file" accept="image/*" className="sr-only" tabIndex={-1}
                aria-label="Choose an image file"
                onChange={(e) => { void handleFile(e.target.files?.[0]); e.target.value = ""; }}
              />
            </div>
            {inputError && <p role="alert" className="mt-3 border-l-2 border-accent pl-3 text-sm">{inputError}</p>}
            {source?.kind === "image" && <p className="num mt-3 truncate text-xs text-mute">Loaded: {source.name}</p>}
          </div>

          <div id="dr-panel-draw" role="tabpanel" aria-labelledby="dr-tab-draw" hidden={tab !== "draw"} className="pt-5">
            <DrawPad onChange={(c) => choose(c ? { kind: "draw", canvas: c } : null)} />
          </div>

          <div id="dr-panel-dataset" role="tabpanel" aria-labelledby="dr-tab-dataset" hidden={tab !== "dataset"} className="pt-5">
            <p className="text-sm text-mute">No picture handy? Use one from the dataset. These are the 360 test digits the model never trained on.</p>
            <div className="mt-3 flex flex-wrap items-center gap-1.5" role="group" aria-label="Filter by digit">
              <button type="button" className="chip" aria-pressed={filter === "all"} onClick={() => setFilter("all")}>All</button>
              {Array.from({ length: 10 }, (_, d) => (
                <button key={d} type="button" className="chip" aria-pressed={filter === d} onClick={() => setFilter(d)}>{d}</button>
              ))}
              <button type="button" className="btn ml-auto py-1 text-xs" onClick={() => setSeed((s) => s + 1)}>Shuffle</button>
            </div>
            {samplesErr && <p role="alert" className="mt-3 border-l-2 border-accent pl-3 text-sm">{samplesErr}</p>}
            {!samples && !samplesErr && <p className="mt-4 text-sm text-mute" aria-live="polite">Loading samples…</p>}
            {samples && (
              <ul className="mt-3 grid grid-cols-4 gap-2 min-[420px]:grid-cols-6 sm:gap-1.5">
                {visible.map((s) => {
                  const on = source?.kind === "sample" && source.sample.id === s.id;
                  return (
                    <li key={s.id}>
                      <button
                        type="button"
                        onClick={() => choose({ kind: "sample", sample: s })}
                        aria-label={`Dataset sample ${s.id + 1}`}
                        aria-pressed={on}
                        className={`block aspect-square w-full border p-0.5 transition-colors ${on ? "border-ink bg-ink" : "border-rule hover:border-ink"}`}
                      >
                        <PixelGrid pixels={s.pixels.flat().map((v) => v / 16)} variant="print" className="pixelated h-full w-full" title={`Sample ${s.id + 1}`} />
                      </button>
                    </li>
                  );
                })}
              </ul>
            )}
            {samples && <p className="num mt-2 text-xs text-mute">{visible.length} shown{filter === "all" ? "" : ` of digit ${filter}`}. Labels are hidden until you pick one.</p>}
          </div>
        </div>

        {/* ---------- result ---------- */}
        <div ref={resultRef} aria-live="polite" aria-atomic="false" className="scroll-mt-4 @2xl:min-h-[22rem] border-t border-rule pt-6 @2xl:border-l @2xl:border-t-0 @2xl:pl-10 @2xl:pt-0">
          {phase === "loading" && (
            <div role="status" className="max-w-xs pt-2">
              <p className="num text-sm">Loading the model (about 330 KB)…</p>
              <div className="loading-bar mt-3" />
            </div>
          )}

          {phase === "error" && (
            <div role="alert" className="border-l-2 border-accent pl-3">
              <p className="font-medium">Could not read that.</p>
              <p className="mt-1 text-sm text-mute">{message}</p>
              {source && (
                <button type="button" className="btn mt-3" onClick={() => void run(source, flip, autoCrop)}>Try again</button>
              )}
            </div>
          )}

          {phase === "idle" && !outcome && (
            <div className="flex flex-col justify-center @2xl:h-full">
              <p className="hidden font-serif text-[7rem] leading-none text-rule-strong @2xl:block" aria-hidden>—</p>
              <p className="max-w-xs text-sm text-mute @2xl:mt-3">Nothing to read yet. Upload a picture, draw a digit, or pick one from the dataset.</p>
            </div>
          )}

          {outcome && phase !== "loading" && phase !== "error" && (
            <div>
              <div className="flex flex-wrap items-end gap-x-6 gap-y-3">
                {sure ? (
                  <p className="font-serif text-[7rem] font-medium leading-[0.85] text-accent sm:text-[8.5rem]" style={{ fontVariationSettings: '"opsz" 144' }}
                    aria-label={`Predicted digit ${best}`}>{best}</p>
                ) : (
                  <p className="font-serif text-5xl italic leading-none sm:text-6xl">Not sure</p>
                )}
                <div className="pb-1">
                  <p className="label">{sure ? "Confidence" : "Closest guess"}</p>
                  <p className="num text-2xl font-medium">{sure ? "" : `${best} at `}{(conf * 100).toFixed(1)}%</p>
                  <p className="num mt-1 text-xs text-mute">
                    Top 3: {top3.map((t) => `${t.d} (${(t.p * 100).toFixed(1)}%)`).join(", ")}
                  </p>
                </div>
              </div>

              {!sure && (
                <p className="mt-3 max-w-md text-sm">The model is not confident about this one, so it is not going to pretend. A thicker, more centered digit usually helps.</p>
              )}

              {sure && top3[1].p >= 0.15 && (
                <p className="mt-3 max-w-md border-l-2 border-ink pl-3 text-sm">
                  Close call: {top3[1].d} is also likely ({(top3[1].p * 100).toFixed(0)}%). At 8×8 pixels some digits look alike, 4 and 9 for example.
                </p>
              )}

              {outcome.prep?.multiple && (
                <p className="mt-3 max-w-md border-l-2 border-ink pl-3 text-sm">
                  This looks like more than one digit. The model reads a single digit at a time, so clear the pad and try one.
                </p>
              )}

              {sampleTruth && (
                <p className="mt-3 text-sm" data-testid="truth">
                  True label: <span className="num font-medium">{sampleTruth.label}</span>.{" "}
                  {best === sampleTruth.label ? "The model got it right." : <span className="font-medium">The model got this one wrong.</span>}
                </p>
              )}

              <div className="mt-5">
                <ProbBars probs={outcome.probs} winner={best} emphasize={sure} />
              </div>

              <div className="mt-6 border-t border-rule pt-4">
                <p className="label">What the model actually saw</p>
                <div className="mt-3 flex items-start gap-4">
                  <figure className="w-28 shrink-0 @md:w-36">
                    <div className="aspect-square border border-ink">
                      <PixelGrid pixels={outcome.pixels} className="pixelated h-full w-full" title="The 8 by 8 input the network received" />
                    </div>
                    <figcaption className="num mt-1.5 text-[0.6875rem] leading-snug text-mute">8×8 input, 0 to 1. Light strokes on dark, as in training.</figcaption>
                  </figure>
                  <figure className="w-28 shrink-0 @md:w-36">
                    <div className="aspect-square border border-rule-strong bg-card">
                      <SourcePreview source={outcome.source} />
                    </div>
                    <figcaption className="num mt-1.5 text-[0.6875rem] leading-snug text-mute">{outcome.source.kind === "sample" ? "Dataset sample, as printed." : "Your picture."}</figcaption>
                  </figure>
                </div>
              </div>
            </div>
          )}

          {/* toggles stay mounted so they can be changed before and after a result */}
          {source && phase !== "loading" && (
            <fieldset className="mt-5 border-t border-rule pt-4" disabled={isSample}>
              <legend className="sr-only">Image preparation</legend>
              <div className="flex flex-wrap gap-x-6 gap-y-2 text-sm">
                <label className="flex cursor-pointer items-center gap-2">
                  <input type="checkbox" className="h-4 w-4 accent-ink" checked={flip}
                    onChange={(e) => { setFlip(e.target.checked); void run(source, e.target.checked, autoCrop); }} />
                  <span>Invert{outcome?.prep ? <span className="text-mute"> (auto: {outcome.prep.autoInverted ? "inverted" : "not inverted"})</span> : null}</span>
                </label>
                <label className="flex cursor-pointer items-center gap-2">
                  <input type="checkbox" className="h-4 w-4 accent-ink" checked={autoCrop}
                    onChange={(e) => { setAutoCrop(e.target.checked); void run(source, flip, e.target.checked); }} />
                  <span>Auto-crop to digit</span>
                </label>
              </div>
              {isSample && <p className="mt-1 text-xs text-mute">Not used for dataset samples, they are already 8×8.</p>}
            </fieldset>
          )}

          <p className="mt-5 max-w-md text-sm text-mute">
            This model only sees 8×8 pixels, so neat, thick, centered digits work best. Photos of messy handwriting can be wrong.
          </p>
        </div>
      </div>
    </div>
  );
}
