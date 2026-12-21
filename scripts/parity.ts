// Checks the TypeScript inference against reference outputs saved by ml/train.py.
// Run: npm run test:parity
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { DigitCnn, argmax, type DigitCnnJson } from "../lib/digitCnn";
import { SpamModel, type SpamJson } from "../lib/spam";

const root = resolve(__dirname, "..");
const read = (p: string) => JSON.parse(readFileSync(resolve(root, p), "utf8"));

const ref = read("ml/reference.json");
const cnn = new DigitCnn(read("public/models/digit_cnn.json") as DigitCnnJson);
const spam = new SpamModel(read("public/models/spam.json") as SpamJson);

let failed = 0;
const fail = (msg: string) => { failed++; if (failed <= 15) console.error("  FAIL " + msg); };

// ---- digits ----
{
  const inputs: number[][][] = ref.digitInputs;
  let maxDiff = 0, classMismatch = 0;
  inputs.forEach((img, n) => {
    const px = new Float32Array(64);
    for (let y = 0; y < 8; y++) for (let x = 0; x < 8; x++) px[y * 8 + x] = img[y][x] / 16;
    const p = cnn.predict(px);
    for (let k = 0; k < 10; k++) maxDiff = Math.max(maxDiff, Math.abs(p[k] - ref.digitProbs[n][k]));
    if (argmax(p) !== ref.digitPred[n]) { classMismatch++; fail(`digit #${n} class ${argmax(p)} != ${ref.digitPred[n]}`); }
  });
  if (maxDiff > 1e-4) fail(`digit prob max diff ${maxDiff} > 1e-4`);
  console.log(`digits: ${inputs.length} images, max prob diff ${maxDiff.toExponential(2)}, class mismatches ${classMismatch}`);
}

// ---- spam ----
{
  const texts: string[] = ref.spamTexts;
  let dNb = 0, dSvm = 0, nbMis = 0, svmMis = 0;
  texts.forEach((t, n) => {
    const r = spam.score(t);
    // NB joint log-likelihoods are compared as-is (same scale as sklearn's predict_joint_log_proba)
    dNb = Math.max(dNb, Math.abs(r.nbJoint[0] - ref.nbJoint[n][0]), Math.abs(r.nbJoint[1] - ref.nbJoint[n][1]));
    dSvm = Math.max(dSvm, Math.abs(r.svmDecision - ref.svmDecision[n]));
    if ((r.nb.label === "spam" ? 1 : 0) !== ref.nbPred[n]) { nbMis++; fail(`NB label mismatch on test #${n}`); }
    if ((r.svm.label === "spam" ? 1 : 0) !== ref.svmPred[n]) { svmMis++; fail(`SVM label mismatch on test #${n}`); }
  });
  if (dNb > 1e-4) fail(`NB score max diff ${dNb} > 1e-4`);
  if (dSvm > 1e-4) fail(`SVM score max diff ${dSvm} > 1e-4`);
  console.log(`spam: ${texts.length} messages, NB max diff ${dNb.toExponential(2)} (${nbMis} label mismatches), SVM max diff ${dSvm.toExponential(2)} (${svmMis} label mismatches)`);
}

if (failed) { console.error(`\nparity FAILED (${failed} problems)`); process.exit(1); }
console.log("\nparity OK");
