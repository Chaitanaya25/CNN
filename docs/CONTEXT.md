# Project context (paste into a new chat)

**What**: "Digit and Spam Lab", a Next.js (App Router) + TypeScript + Tailwind v4 site with two ML tools that run fully in the browser. Author: Chaitanaya Srivastava (B.Tech CSE Data Science, Galgotias University), AI internship at Codec Technologies India, 18 Nov to 18 Dec 2026. Repo: Chaitanaya25/CNN. No backend, no API routes, no env vars, no database.

**Models** (trained by `ml/train.py`, TensorFlow/Keras 3 and scikit-learn, seed 42)
1. Digit CNN on sklearn UCI digits (1,797 images 8×8, values 0-16, divided by 16). Split 80/20 stratified: 1,437 train / 360 test. Conv2D32(3×3,relu,same) → MaxPool2 → Conv2D64 → MaxPool2 → Flatten(256) → Dense64 relu → Dropout0.3 → Dense10 softmax. 35,914 params. Adam, sparse CE, 30 epochs, batch 32, validation_split 0.1. Trained on the 1,293 fitting images (10% of train held out un-augmented for validation) augmented 30× plus 2,600 synthetic stroke-drawn digits (`ml/strokes.py`) = 42,683 fitting images. **Test accuracy 99.17%** (357/360), macro P/R/F1 99.20/99.15/99.16. (The un-augmented model from the internship report scored 98.06%; augmentation was added because hand-drawn 4s were read as 9s.)
2. Spam, SMS Spam Collection (5,574 rows: 4,827 ham, 747 spam; from a GitHub copy of the UCI file at `ml/data/sms.tsv`, because the UCI host was blocked). Split 80/20 stratified: 4,459 / 1,115 (149 spam in test). `TfidfVectorizer(ngram_range=(1,2), stop_words="english", min_df=2)` → 7,234 terms. MultinomialNB(alpha=0.1): acc 98.48%, spam P 97.14 / R 91.28 / F1 94.12, CM [[962,4],[13,136]]. LinearSVC(C=1): acc 98.39%, P 97.81 / R 89.93 / F1 93.71, CM [[963,3],[15,134]].

**Files**
- `ml/train.py`, `ml/strokes.py` (synthetic stroke digits), `ml/requirements.txt`, `ml/reference.json` (reference outputs for parity), `ml/data/sms.tsv`.
- `public/models/digit_cnn.json` (layer list, Keras layouts, a `format` key explains: conv kernels HWIO, dense in×out, NHWC flatten), `spam.json` (vocabulary term→index, idf, sklearn stop words, tokenizer settings, NB `featureLogProb`/`classLogPrior`, SVM `coef`/`intercept`, classes [ham, spam]), `metrics.json` (everything shown on /results). Floats rounded to 6 decimals.
- `public/data/digit_samples.json` (360 test images raw 0-16 with label and CNN prediction), `spam_samples.json` (12 real test messages, filtered to exclude explicit text).
- `lib/digitCnn.ts` (forward pass), `lib/spam.ts` (sklearn-equivalent tokenise/TF-IDF/NB/SVM, top terms, highlight segments), `lib/imagePrep.ts` (photo → 8×8), `lib/models.ts` (lazy cached fetch with 20 s timeout).
- `components/` DigitReader (tabs Upload/Draw/Dataset, results, toggles), DrawPad, SpamCheck, PixelGrid, ProbBars, Tabs, charts (SVG), Header/Footer. `app/page.tsx` (home), `app/results/page.tsx` (server component reading metrics.json at build).
- `scripts/parity.ts` (`npm run test:parity`), `scripts/prep-check.ts` and `scripts/draw-check.ts` (image-prep sanity checks on fake photos and on stroke-drawn digits).

**Key decisions**
- Inference in the browser because Vercel cannot host TensorFlow and it keeps user data on-device. Weights are fetched on demand, not bundled.
- Parity test: digit probs within 1e-4 and equal classes on 360 images; spam scores within 1e-4 and equal labels on 1,115 messages (observed max diffs ~1e-5, 3e-6, 2e-6).
- Image prep: border-median background, auto-invert, 2/98 percentile stretch, bbox crop, thicken thin strokes (dilate to about 14% of the digit height), widen narrow digits to at least 5 px, area-average to longest side 8px, centre by COM blended 50/50 with box centre, warn if two digits side by side. Deviates from the brief's "about 7 px, COM only" because measured accuracy on prepared fake photos went 26% → 99%.
- Training deviates from the brief (plain UCI, no augmentation) so drawn digits work: see Models above.
- Confidence below 60% shows "Not sure".
- Design: flat colour, paper #F4F1EA, ink #16161A, single accent #C13A22, Fraunces / Inter Tight / JetBrains Mono, hairline borders, no gradients or emoji.

**Commands**: `npm install`, `npm run dev`, `npm run lint`, `npm run build`, `npm run test:parity`; retrain: `cd ml && pip install -r requirements.txt && python train.py`. Deploy: Vercel, framework Next.js, no env vars.

**Known limits**: 8×8 UCI digits are not MNIST; phone photos of messy handwriting can be wrong; about 1 in 10 spam gets through; English SMS only; small test sets (differences of a point are noise); the spam row count differs slightly from the internship report (5,574 vs about 5,572).
