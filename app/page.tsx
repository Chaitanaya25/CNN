import Link from "next/link";
import { DigitReader } from "@/components/DigitReader";
import { SpamCheck } from "@/components/SpamCheck";
import { Footer, Header } from "@/components/Header";

export default function Home() {
  return (
    <>
      <Header current="home" />
      <main id="main">
        <section className="mx-auto grid max-w-[1360px] gap-8 px-5 pb-10 pt-12 sm:px-8 md:grid-cols-[minmax(0,7fr)_minmax(0,4fr)] md:pt-16">
          <div>
            <h1 className="font-serif text-4xl leading-[1.05] font-medium tracking-tight sm:text-6xl" style={{ fontVariationSettings: '"opsz" 144' }}>
              Two small models,<br />running in this tab.
            </h1>
            <p className="mt-5 max-w-xl text-lg text-mute">
              One reads handwritten digits. The other decides whether a text message is spam. Both are tiny, both are
              trained on small public datasets, and both are honest about when they are guessing.
            </p>
          </div>
          <div className="self-end border-l border-rule-strong pl-5 text-sm">
            <p className="label">Privacy</p>
            <p className="mt-1.5">
              There is no server behind this page. Your pictures and text are processed on your device and never sent
              anywhere. The models are plain JSON files, and the maths runs in your browser.
            </p>
            <p className="mt-3 text-mute">
              <Link href="/results" className="underline underline-offset-4 hover:text-ink">See how well they actually do</Link>
            </p>
          </div>
        </section>

        <div className="mx-auto grid max-w-[1360px] border-t border-rule-strong px-5 sm:px-8 xl:grid-cols-[minmax(0,7fr)_minmax(0,5fr)]">
          <section aria-labelledby="digit-h" className="py-10 xl:pr-10">
            <p className="label">01</p>
            <h2 id="digit-h" className="mb-6 mt-1 font-serif text-3xl font-medium">Digit reader</h2>
            <DigitReader />
          </section>
          <section aria-labelledby="spam-h" className="border-t border-rule-strong py-10 xl:border-l xl:border-t-0 xl:pl-10">
            <p className="label">02</p>
            <h2 id="spam-h" className="mb-6 mt-1 font-serif text-3xl font-medium">Spam check</h2>
            <SpamCheck />
          </section>
        </div>

        <section aria-labelledby="how-h" className="mx-auto max-w-[1360px] border-t border-rule-strong px-5 py-10 sm:px-8">
          <p className="label">03</p>
          <h2 id="how-h" className="mb-6 mt-1 font-serif text-3xl font-medium">How it works</h2>
          <ol className="grid gap-8 md:grid-cols-3">
            {[
              ["Train in Python", "A script trains a small convolutional network on the 8×8 UCI digits, and a Naive Bayes and a linear SVM on the SMS Spam Collection."],
              ["Export to JSON", "The weights, the vocabulary and the test results are written to plain files. They are checked in, so hosting needs no Python at all."],
              ["Run in the browser", "A hand-written forward pass reproduces the Python predictions to within 0.0001 on every test example. That check lives in the repo."],
            ].map(([t, d], i) => (
              <li key={t} className="border-t border-ink pt-3">
                <p className="num text-xs text-mute">Step {i + 1}</p>
                <p className="mt-1 font-serif text-xl">{t}</p>
                <p className="mt-2 text-sm text-mute">{d}</p>
              </li>
            ))}
          </ol>
        </section>
      </main>
      <Footer />
    </>
  );
}
