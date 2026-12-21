"use client";
import { useEffect, useRef, useState } from "react";
import type { ModelVerdict, SpamResult } from "@/lib/spam";
import { loadSpam, loadSpamSamples, type SpamSample } from "@/lib/models";
import type { SpamModel } from "@/lib/spam";

type Segs = { text: string; kind: "spam" | "ham" | null }[];
interface Out { result: SpamResult; nbSegs: Segs; svmSegs: Segs; text: string }

function Message({ segs }: { segs: Segs }) {
  return (
    <p className="max-h-36 overflow-auto whitespace-pre-wrap break-words border border-rule bg-card p-2.5 text-sm leading-relaxed">
      {segs.map((s, i) =>
        s.kind === "spam" ? <mark key={i} className="bg-accent/15 px-px text-ink underline decoration-accent decoration-2 underline-offset-2">{s.text}</mark>
        : s.kind === "ham" ? <mark key={i} className="bg-wash px-px text-ink underline decoration-mute decoration-dotted decoration-2 underline-offset-2">{s.text}</mark>
        : <span key={i}>{s.text}</span>)}
    </p>
  );
}

function Verdict({ name, kind, v, segs }: { name: string; kind: "nb" | "svm"; v: ModelVerdict; segs: Segs }) {
  const spam = v.label === "spam";
  return (
    <div className="min-w-0">
      <p className="label">{name}</p>
      <p className={`mt-1 font-serif text-4xl leading-none ${spam ? "text-accent" : ""}`}>{spam ? "Spam" : "Not spam"}</p>
      <p className="num mt-2 text-sm">
        {kind === "nb"
          ? <>P(spam) <span className="font-medium">{((v.probability ?? 0) * 100).toFixed(1)}%</span></>
          : <>Score <span className="font-medium">{v.score >= 0 ? "+" : ""}{v.score.toFixed(2)}</span> <span className="text-mute">(spam if above 0)</span></>}
      </p>
      <div className="mt-3"><Message segs={segs} /></div>
      <p className="label mt-3">Terms that pushed it</p>
      {v.terms.length === 0 ? (
        <p className="mt-1 text-sm text-mute">No known terms. This is close to a coin flip on the prior.</p>
      ) : (
        <ul className="mt-1.5 space-y-1">
          {v.terms.map((t) => (
            <li key={t.term} className="flex items-baseline justify-between gap-3 text-sm">
              <span className="min-w-0 truncate">
                <span className={`mr-1.5 inline-block h-2 w-2 ${t.weight > 0 ? "bg-accent" : "bg-mute"}`} aria-hidden />
                {t.term}
              </span>
              <span className="num shrink-0 text-xs text-mute">{t.weight > 0 ? "toward spam" : "toward ham"} {Math.abs(t.weight).toFixed(2)}</span>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

export function SpamCheck() {
  const [text, setText] = useState("");
  const [samples, setSamples] = useState<SpamSample[] | null>(null);
  const [shift, setShift] = useState(0);
  const [phase, setPhase] = useState<"idle" | "loading" | "error">("idle");
  const [error, setError] = useState("");
  const [out, setOut] = useState<Out | null>(null);
  const model = useRef<SpamModel | null>(null);
  const outRef = useRef<HTMLDivElement>(null);

  useEffect(() => { loadSpamSamples().then(setSamples).catch(() => setSamples([])); }, []);

  async function check(value = text) {
    const t = value.trim();
    if (!t) { setError("Type or paste a message first."); setPhase("error"); setOut(null); return; }
    try {
      if (!model.current) { setPhase("loading"); setError(""); model.current = await loadSpam(); }
      const m = model.current;
      const result = m.score(t, 6);
      setOut({ result, text: t, nbSegs: m.segments(t, result.nb.terms), svmSegs: m.segments(t, result.svm.terms) });
      setPhase("idle"); setError("");
      requestAnimationFrame(() => {
        const el = outRef.current;
        if (el && el.getBoundingClientRect().top > window.innerHeight * 0.6) {
          el.scrollIntoView({ behavior: window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth", block: "start" });
        }
      });
    } catch (e) {
      setOut(null); setPhase("error");
      setError(e instanceof Error ? e.message : "Could not load the spam model.");
    }
  }

  // six chips out of the twelve, a few at a time, so both classes show up
  const chips = samples && samples.length > 0
    ? Array.from({ length: Math.min(6, samples.length) }, (_, i) => samples[(i + shift) % samples.length])
    : [];
  const disagree = out && out.result.nb.label !== out.result.svm.label;

  return (
    <div className="@container">
      <label htmlFor="spam-text" className="label block">Message</label>
      <textarea
        id="spam-text" value={text} rows={6}
        onChange={(e) => setText(e.target.value)}
        onKeyDown={(e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); void check(); } }}
        placeholder="Paste a text message here"
        className="mt-1.5 block w-full resize-y border border-rule-strong bg-card p-3 text-[0.95rem] leading-relaxed placeholder:text-mute"
      />
      <div className="mt-2 flex flex-wrap items-center gap-3">
        <button type="button" className="btn btn-primary" onClick={() => void check()} disabled={phase === "loading"}>Check</button>
        <span className="num text-xs text-mute">Ctrl/Cmd + Enter</span>
        <span className="num ml-auto text-xs text-mute" aria-live="off">{text.length} characters</span>
      </div>

      <div className="mt-5">
        <div className="flex items-baseline justify-between">
          <p className="label">Real messages from the test set</p>
          {samples && samples.length > 6 && (
            <button type="button" className="chip border-transparent underline" onClick={() => setShift((s) => s + 6)}>More</button>
          )}
        </div>
        <ul className="mt-2 grid gap-1.5 sm:flex sm:flex-wrap">
          {chips.map((s) => (
            <li key={s.id}>
              <button type="button" className="chip w-full text-left sm:w-auto sm:max-w-[15rem] sm:truncate" title={s.text}
                onClick={() => { setText(s.text); void check(s.text); }}>
                <span className="text-mute">{s.label}</span> · {s.text.length > 26 ? s.text.slice(0, 26).trimEnd() + "…" : s.text}
              </button>
            </li>
          ))}
          {samples === null && <li className="text-sm text-mute">Loading examples…</li>}
        </ul>
      </div>

      <div ref={outRef} aria-live="polite" className="scroll-mt-4 mt-6 border-t border-rule pt-5">
        {phase === "loading" && (
          <div role="status" className="max-w-xs">
            <p className="num text-sm">Loading the spam models (about 390 KB)…</p>
            <div className="loading-bar mt-3" />
          </div>
        )}
        {phase === "error" && (
          <div role="alert" className="border-l-2 border-accent pl-3 text-sm">
            <p>{error}</p>
            {text.trim() && <button type="button" className="btn mt-2" onClick={() => void check()}>Try again</button>}
          </div>
        )}
        {phase === "idle" && !out && <p className="max-w-sm text-sm text-mute">Nothing checked yet. Paste a message or tap one of the examples.</p>}

        {out && phase === "idle" && (
          <div>
            {disagree && (
              <p className="mb-4 border-l-2 border-ink pl-3 text-sm">
                <span className="font-medium">The two models disagree.</span> Naive Bayes says {out.result.nb.label === "spam" ? "spam" : "not spam"}, the SVM says {out.result.svm.label === "spam" ? "spam" : "not spam"}. Treat this one as unsure and read it yourself.
              </p>
            )}
            {!disagree && (
              <p className="mb-4 text-sm text-mute">Both models agree: {out.result.nb.label === "spam" ? "spam" : "not spam"}.</p>
            )}
            <div className="grid gap-6 @lg:grid-cols-2 @lg:gap-0 @lg:divide-x @lg:divide-rule">
              <div className="@lg:pr-5"><Verdict name="Naive Bayes" kind="nb" v={out.result.nb} segs={out.nbSegs} /></div>
              <div className="border-t border-rule pt-6 @lg:border-t-0 @lg:pl-5 @lg:pt-0"><Verdict name="Linear SVM" kind="svm" v={out.result.svm} segs={out.svmSegs} /></div>
            </div>
            {out.result.known === 0 && (
              <p className="mt-4 text-sm text-mute">None of the words in this message are in the model&apos;s vocabulary, so both models are mostly guessing.</p>
            )}
          </div>
        )}
      </div>

      <p className="mt-5 max-w-md text-sm text-mute">
        Trained on English SMS messages. Email or other languages may behave badly.
      </p>
    </div>
  );
}
