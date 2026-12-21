// Lazy, cached fetches of the JSON assets in /public. Nothing here is bundled.
import { DigitCnn, type DigitCnnJson } from "./digitCnn";
import { SpamModel, type SpamJson } from "./spam";

export interface DigitSample { id: number; pixels: number[][]; label: number; pred: number }
export interface SpamSample { id: number; text: string; label: "spam" | "ham"; nb: "spam" | "ham"; svm: "spam" | "ham" }

const TIMEOUT_MS = 20000;

async function fetchJson<T>(url: string): Promise<T> {
  const ctl = new AbortController();
  const timer = setTimeout(() => ctl.abort(), TIMEOUT_MS);
  try {
    const res = await fetch(url, { signal: ctl.signal });
    if (!res.ok) throw new Error(`Could not load ${url} (HTTP ${res.status}).`);
    return (await res.json()) as T;
  } catch (e) {
    if ((e as Error).name === "AbortError") {
      throw new Error("Loading took longer than 20 seconds. Check your connection and try again.");
    }
    throw e instanceof Error ? e : new Error("Could not load the model.");
  } finally {
    clearTimeout(timer);
  }
}

const cache = new Map<string, Promise<unknown>>();
function once<T>(key: string, make: () => Promise<T>): Promise<T> {
  let p = cache.get(key) as Promise<T> | undefined;
  if (!p) {
    p = make();
    cache.set(key, p);
    p.catch(() => cache.delete(key)); // allow retry after a failure
  }
  return p;
}

export const loadCnn = () =>
  once("cnn", async () => new DigitCnn(await fetchJson<DigitCnnJson>("/models/digit_cnn.json")));
export const loadSpam = () =>
  once("spam", async () => new SpamModel(await fetchJson<SpamJson>("/models/spam.json")));
export const loadDigitSamples = () => once("digits", () => fetchJson<DigitSample[]>("/data/digit_samples.json"));
export const loadSpamSamples = () => once("spamSamples", () => fetchJson<SpamSample[]>("/data/spam_samples.json"));
