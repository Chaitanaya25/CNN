import type { Metadata } from "next";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { ConfusionGrid, LineChart, Stat } from "@/components/charts";
import { Footer, Header } from "@/components/Header";

export const metadata: Metadata = {
  title: "Results · Digit and Spam Lab",
  description: "Test-set results for the digit CNN and the spam classifiers, read straight from the training run.",
};

interface SpamBlock { accuracy: number; precision: number; recall: number; f1: number; confusionMatrix: number[][] }
interface Metrics {
  digits: {
    train: number; test: number; validation: number; augmentation: { copies: number; synthetic: number; fitImages: number }; epochs: number; batchSize: number; trainableParams: number;
    accuracy: number; macroPrecision: number; macroRecall: number; macroF1: number;
    confusionMatrix: number[][];
    history: { accuracy: number[]; val_accuracy: number[]; loss: number[]; val_loss: number[] };
  };
  spam: { counts: { total: number; spam: number; ham: number; train: number; test: number; vocabulary: number }; nb: SpamBlock; svm: SpamBlock };
}

const pct = (v: number, d = 2) => `${(v * 100).toFixed(d)}%`;
const int = (v: number) => v.toLocaleString("en-US");

export default function Results() {
  const m = JSON.parse(readFileSync(join(process.cwd(), "public/models/metrics.json"), "utf8")) as Metrics;
  const d = m.digits, s = m.spam;
  const wrongDigits = d.confusionMatrix.flat().reduce((a, b) => a + b, 0) - d.confusionMatrix.reduce((a, r, i) => a + r[i], 0);
  const fn = (b: SpamBlock) => b.confusionMatrix[1][0];
  const fp = (b: SpamBlock) => b.confusionMatrix[0][1];
  const oneIn = (b: SpamBlock) => Math.round(1 / (1 - b.recall));
  const spamShare = s.counts.spam / s.counts.total;
  const testSpam = s.nb.confusionMatrix[1][0] + s.nb.confusionMatrix[1][1];
  const digitLabels = Array.from({ length: 10 }, (_, i) => String(i));
  const rows: [string, string, string][] = [
    ["Accuracy", pct(s.nb.accuracy), pct(s.svm.accuracy)],
    ["Precision (spam)", pct(s.nb.precision), pct(s.svm.precision)],
    ["Recall (spam)", pct(s.nb.recall), pct(s.svm.recall)],
    ["F1 (spam)", pct(s.nb.f1), pct(s.svm.f1)],
    ["Spam missed", `${fn(s.nb)} of ${testSpam}`, `${fn(s.svm)} of ${testSpam}`],
    ["Real messages flagged", `${fp(s.nb)} of ${s.nb.confusionMatrix[0][0] + fp(s.nb)}`, `${fp(s.svm)} of ${s.svm.confusionMatrix[0][0] + fp(s.svm)}`],
  ];

  return (
    <>
      <Header current="results" />
      <main id="main" className="mx-auto max-w-[1360px] px-5 sm:px-8">
        <section className="grid gap-6 pb-10 pt-12 md:grid-cols-[minmax(0,7fr)_minmax(0,4fr)] md:pt-16">
          <h1 className="font-serif text-4xl leading-[1.05] font-medium tracking-tight sm:text-6xl" style={{ fontVariationSettings: '"opsz" 144' }}>
            What the test sets say.
          </h1>
          <p className="self-end border-l border-rule-strong pl-5 text-sm text-mute">
            Every number here is read from <span className="num">metrics.json</span>, which the training script writes after
            scoring each model on data it never saw. Nothing is typed in by hand.
          </p>
        </section>

        {/* ---------- 01 digits ---------- */}
        <section aria-labelledby="r1" className="border-t border-rule-strong py-10">
          <p className="label">01</p>
          <h2 id="r1" className="mb-6 mt-1 font-serif text-3xl font-medium">Digit CNN</h2>
          <div className="grid grid-cols-2 gap-x-6 gap-y-5 md:grid-cols-4">
            <Stat label="Accuracy" value={pct(d.accuracy)} note={`${d.test - wrongDigits} of ${d.test} test digits`} />
            <Stat label="Macro precision" value={pct(d.macroPrecision)} />
            <Stat label="Macro recall" value={pct(d.macroRecall)} />
            <Stat label="Macro F1" value={pct(d.macroF1)} />
          </div>
          <p className="num mt-4 text-xs text-mute">
            {int(d.train)} train / {int(d.test)} test, stratified 80/20. {int(d.trainableParams)} trainable parameters. {d.epochs} epochs, batch {d.batchSize}. {int(d.validation)} training images held out for validation; the rest are augmented {d.augmentation.copies}× (small rotations, scaling, shear, shifts, stroke thickness) and {int(d.augmentation.synthetic)} synthetic stroke-drawn digits are added, {int(d.augmentation.fitImages)} fitting images in total. Validation and test images are never augmented.
          </p>

          <div className="mt-10 grid gap-10 lg:grid-cols-[minmax(0,5fr)_minmax(0,6fr)]">
            <ConfusionGrid matrix={d.confusionMatrix} labels={digitLabels} caption={`Confusion matrix, ${d.test} test digits. ${wrongDigits} mistakes in red.`} cell="2.4rem" />
            <div className="grid gap-8 sm:grid-cols-2 lg:grid-cols-1 xl:grid-cols-2">
              <LineChart title="Accuracy per epoch" yMin={0.3} yMax={1} yTicks={[0.4, 0.6, 0.8, 1]} format={(v) => `${Math.round(v * 100)}%`}
                series={[{ name: "train", values: d.history.accuracy, color: "#8a8372" }, { name: "validation", values: d.history.val_accuracy, color: "#16161a" }]} />
              <LineChart title="Loss per epoch" yMin={0} yMax={2.2} yTicks={[0, 0.5, 1, 1.5, 2]} format={(v) => v.toFixed(1)}
                series={[{ name: "train", values: d.history.loss, color: "#8a8372" }, { name: "validation", values: d.history.val_loss, color: "#16161a" }]} />
            </div>
          </div>
        </section>

        {/* ---------- 02 spam ---------- */}
        <section aria-labelledby="r2" className="border-t border-rule-strong py-10">
          <p className="label">02</p>
          <h2 id="r2" className="mb-6 mt-1 font-serif text-3xl font-medium">Spam classifiers</h2>
          <div className="grid gap-10 lg:grid-cols-[minmax(0,5fr)_minmax(0,6fr)]">
            <div>
              <table className="w-full text-sm">
                <caption className="label pb-2 text-left">Naive Bayes vs linear SVM, spam class, {int(s.counts.test)} test messages</caption>
                <thead>
                  <tr className="border-b border-ink text-left">
                    <th scope="col" className="py-2 font-medium"><span className="sr-only">Metric</span></th>
                    <th scope="col" className="num py-2 pl-4 text-right font-medium">Naive Bayes</th>
                    <th scope="col" className="num py-2 pl-4 text-right font-medium">Linear SVM</th>
                  </tr>
                </thead>
                <tbody>
                  {rows.map(([k, a, b]) => (
                    <tr key={k} className="border-b border-rule">
                      <th scope="row" className="py-2 text-left font-normal">{k}</th>
                      <td className="num py-2 text-right">{a}</td>
                      <td className="num py-2 text-right">{b}</td>
                    </tr>
                  ))}
                </tbody>
              </table>

              <div className="mt-8">
                <p className="label">Class balance, {int(s.counts.total)} messages</p>
                <div className="mt-2 flex h-4 w-full" role="img" aria-label={`${int(s.counts.ham)} ham, ${int(s.counts.spam)} spam, ${pct(spamShare, 1)} spam`}>
                  <span className="bg-ink" style={{ width: `${(1 - spamShare) * 100}%` }} />
                  <span className="bg-rule-strong" style={{ width: `${spamShare * 100}%` }} />
                </div>
                <p className="num mt-2 flex justify-between text-xs">
                  <span>ham {int(s.counts.ham)} ({pct(1 - spamShare, 1)})</span>
                  <span>spam {int(s.counts.spam)} ({pct(spamShare, 1)})</span>
                </p>
                <p className="num mt-2 text-xs text-mute">{int(s.counts.train)} train / {int(s.counts.test)} test, stratified. {int(s.counts.vocabulary)} terms in the vocabulary.</p>
              </div>
            </div>
            <div className="grid gap-8 sm:grid-cols-2">
              <ConfusionGrid matrix={s.nb.confusionMatrix} labels={["ham", "spam"]} caption="Naive Bayes" cell="5rem" head="2.6rem" />
              <ConfusionGrid matrix={s.svm.confusionMatrix} labels={["ham", "spam"]} caption="Linear SVM" cell="5rem" head="2.6rem" />
            </div>
          </div>
        </section>

        {/* ---------- 03 notes ---------- */}
        <section aria-labelledby="r3" className="border-t border-rule-strong py-10">
          <p className="label">03</p>
          <h2 id="r3" className="mb-6 mt-1 font-serif text-3xl font-medium">Honest notes</h2>
          <ul className="grid max-w-5xl gap-x-12 gap-y-6 text-[0.95rem] md:grid-cols-2">
            <li><span className="font-medium">This is the 8×8 UCI digits set, not MNIST.</span> Each image is 64 pixels. It is a much easier and smaller problem than the 28×28 MNIST digits, so {pct(d.accuracy, 1)} here does not compare with MNIST numbers. Photos of real handwriting are squeezed down to 8×8 first, which loses a lot.</li>
            <li><span className="font-medium">Accuracy alone misleads for spam.</span> Only {pct(spamShare, 0)} of messages are spam, so a model that never says spam would already score about {pct(1 - spamShare, 0)}. Recall is the number to watch.</li>
            <li><span className="font-medium">Some spam gets through.</span> Spam recall is {pct(s.nb.recall, 1)} for Naive Bayes and {pct(s.svm.recall, 1)} for the SVM, so roughly 1 in {Math.min(oneIn(s.nb), oneIn(s.svm))} to 1 in {Math.max(oneIn(s.nb), oneIn(s.svm))} spam messages is missed. That is why this is a demo and not a filter you should rely on.</li>
            <li><span className="font-medium">The two models make different trade-offs.</span> Naive Bayes caught more spam but flagged {fp(s.nb)} real message{fp(s.nb) === 1 ? "" : "s"} against {fp(s.svm)} for the SVM. Which is worse depends on whether you would rather read junk or lose a real text.</li>
            <li><span className="font-medium">The models are small and the data is small.</span> {int(d.test)} test digits and {int(testSpam)} test spam messages mean one more or fewer mistake moves the percentages noticeably. Treat differences of a point or less between models as noise.</li>
            <li><span className="font-medium">Narrow training data.</span> The spam set is English SMS from the mid-2000s, mostly UK and Singapore. Modern phishing, email and other languages are outside what it learned.</li>
          </ul>
        </section>
      </main>
      <Footer />
    </>
  );
}
