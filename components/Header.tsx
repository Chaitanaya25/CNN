import Link from "next/link";

export function Header({ current }: { current: "home" | "results" }) {
  const link = (href: string, label: string, on: boolean) => (
    <Link href={href} aria-current={on ? "page" : undefined}
      className={`num text-xs uppercase tracking-[0.08em] ${on ? "text-ink underline decoration-accent decoration-2 underline-offset-4" : "text-mute hover:text-ink"}`}>
      {label}
    </Link>
  );
  return (
    <header className="border-b border-rule-strong">
      <div className="mx-auto flex max-w-[1360px] items-baseline justify-between px-5 py-4 sm:px-8">
        <Link href="/" className="font-serif text-lg font-semibold leading-none">Digit &amp; Spam Lab</Link>
        <nav aria-label="Main" className="flex gap-6">
          {link("/", "Tools", current === "home")}
          {link("/results", "Results", current === "results")}
        </nav>
      </div>
    </header>
  );
}

export function Footer() {
  return (
    <footer className="mt-16 border-t border-rule-strong">
      <div className="mx-auto grid max-w-[1360px] gap-6 px-5 py-8 text-sm text-mute sm:px-8 md:grid-cols-[2fr_1fr]">
        <p className="max-w-xl">
          Built by Chaitanaya Srivastava (B.Tech CSE, Data Science, Galgotias University) during a one-month AI internship at
          Codec Technologies India, 18 November to 18 December 2026.
        </p>
        <p className="num text-xs uppercase tracking-[0.08em] md:text-right">
          <Link href="/results" className="underline underline-offset-4 hover:text-ink">Test results</Link>
          <span className="mx-2">/</span>
          <a href="https://github.com/Chaitanaya25/CNN" className="underline underline-offset-4 hover:text-ink">Source</a>
        </p>
      </div>
    </footer>
  );
}
