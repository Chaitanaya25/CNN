// Spam scoring that mirrors scikit-learn's TfidfVectorizer + MultinomialNB + LinearSVC.

export interface SpamJson {
  tokenizer: { lowercase: boolean; tokenPattern: string; ngramRange: [number, number] };
  stopWords: string[];
  vocabulary: Record<string, number>;
  idf: number[];
  nb: { classLogPrior: number[]; featureLogProb: number[][] };
  svm: { coef: number[]; intercept: number };
}

export interface TermHit {
  term: string;
  /** signed push toward spam (positive) or ham (negative) */
  weight: number;
}

export interface ModelVerdict {
  label: "spam" | "ham";
  /** NB: P(spam). SVM: signed distance from the boundary (spam if > 0). */
  score: number;
  probability?: number;
  /** strongest terms, biggest absolute push first */
  terms: TermHit[];
}

export interface SpamResult {
  nb: ModelVerdict;
  svm: ModelVerdict;
  /** vocabulary terms found in the message (after stop-word removal) */
  known: number;
  /** raw scores, used by the parity test */
  nbJoint: [number, number];
  svmDecision: number;
}

// sklearn's (?u)\b\w\w+\b is a maximal run of 2+ word characters.
// JS \w is ASCII-only, so spell out the unicode word class.
const TOKEN_RE = /[\p{L}\p{N}_]{2,}/gu;

export class SpamModel {
  private stop: Set<string>;
  private vocab: Map<string, number>;

  constructor(private m: SpamJson) {
    this.stop = new Set(m.stopWords);
    this.vocab = new Map(Object.entries(m.vocabulary));
  }

  /** Tokens after lowercase + stop-word removal. */
  tokens(text: string): string[] {
    const t = this.m.tokenizer.lowercase ? text.toLowerCase() : text;
    const all = t.match(TOKEN_RE) ?? [];
    return all.filter((w) => !this.stop.has(w));
  }

  /** L2-normalised tf-idf as sparse index -> value, plus index -> term. */
  vectorize(text: string): { idx: number[]; val: number[]; terms: string[] } {
    const toks = this.tokens(text);
    const [lo, hi] = this.m.tokenizer.ngramRange;
    const counts = new Map<number, number>();
    const termOf = new Map<number, string>();
    for (let n = lo; n <= hi; n++) {
      for (let i = 0; i + n <= toks.length; i++) {
        const g = n === 1 ? toks[i] : toks.slice(i, i + n).join(" ");
        const id = this.vocab.get(g);
        if (id === undefined) continue;
        counts.set(id, (counts.get(id) ?? 0) + 1);
        termOf.set(id, g);
      }
    }
    const idx: number[] = [], val: number[] = [], terms: string[] = [];
    let norm = 0;
    for (const [id, c] of counts) {
      const v = c * this.m.idf[id];
      idx.push(id); val.push(v); terms.push(termOf.get(id)!);
      norm += v * v;
    }
    norm = Math.sqrt(norm);
    if (norm > 0) for (let i = 0; i < val.length; i++) val[i] /= norm;
    return { idx, val, terms };
  }

  score(text: string, topN = 6): SpamResult {
    const { idx, val, terms } = this.vectorize(text);
    const { classLogPrior, featureLogProb } = this.m.nb;
    const j0 = [classLogPrior[0], classLogPrior[1]];
    const nbContrib: TermHit[] = [];
    const svmContrib: TermHit[] = [];
    let dec = this.m.svm.intercept;
    for (let k = 0; k < idx.length; k++) {
      const i = idx[k], x = val[k];
      j0[0] += x * featureLogProb[0][i];
      j0[1] += x * featureLogProb[1][i];
      nbContrib.push({ term: terms[k], weight: x * (featureLogProb[1][i] - featureLogProb[0][i]) });
      const sw = x * this.m.svm.coef[i];
      dec += sw;
      svmContrib.push({ term: terms[k], weight: sw });
    }
    const mx = Math.max(j0[0], j0[1]);
    const e0 = Math.exp(j0[0] - mx), e1 = Math.exp(j0[1] - mx);
    const pSpam = e1 / (e0 + e1);
    const top = (a: TermHit[]) =>
      a.filter((t) => t.weight !== 0)
        .sort((p, q) => Math.abs(q.weight) - Math.abs(p.weight))
        .slice(0, topN);
    return {
      nb: { label: j0[1] > j0[0] ? "spam" : "ham", score: pSpam, probability: pSpam, terms: top(nbContrib) },
      svm: { label: dec > 0 ? "spam" : "ham", score: dec, terms: top(svmContrib) },
      known: idx.length,
      nbJoint: [j0[0], j0[1]],
      svmDecision: dec,
    };
  }

  /**
   * Split the message into plain and highlighted pieces. A piece is highlighted when it is
   * a word of one of the given terms (bigrams light up both words).
   */
  segments(text: string, hits: TermHit[]): { text: string; kind: "spam" | "ham" | null }[] {
    const lower = this.m.tokenizer.lowercase ? text.toLowerCase() : text;
    if (lower.length !== text.length || hits.length === 0) return [{ text, kind: null }];
    const toks: { w: string; s: number; e: number }[] = [];
    const re = new RegExp(TOKEN_RE.source, "gu");
    let m: RegExpExecArray | null;
    while ((m = re.exec(lower))) {
      if (!this.stop.has(m[0])) toks.push({ w: m[0], s: m.index, e: m.index + m[0].length });
    }
    const mark = new Array<"spam" | "ham" | null>(text.length).fill(null);
    for (const h of hits) {
      const words = h.term.split(" ");
      const kind = h.weight > 0 ? "spam" : "ham";
      for (let i = 0; i + words.length <= toks.length; i++) {
        if (words.every((w, k) => toks[i + k].w === w)) {
          for (let k = 0; k < words.length; k++) {
            for (let c = toks[i + k].s; c < toks[i + k].e; c++) if (mark[c] === null) mark[c] = kind;
          }
        }
      }
    }
    const out: { text: string; kind: "spam" | "ham" | null }[] = [];
    let start = 0;
    for (let c = 1; c <= text.length; c++) {
      if (c === text.length || mark[c] !== mark[start]) {
        out.push({ text: text.slice(start, c), kind: mark[start] });
        start = c;
      }
    }
    return out;
  }
}
