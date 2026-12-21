# Digit and Spam Lab

Two small machine-learning models from my one-month AI internship at Codec Technologies India (18 Nov to 18 Dec 2026), packaged as a web app that runs entirely in the browser.

- **Digit reader**: a CNN that recognises handwritten digits (8×8 UCI digits). Upload a photo, draw one, or pick a test image.
- **Spam check**: TF-IDF with Naive Bayes and a linear SVM, side by side, with the words that drove each verdict highlighted.
- **Results page**: the real test-set numbers, confusion matrices and training curves.

Live demo: _add the Vercel URL here after deploying_

There is no backend. Pictures and text never leave your device: the models are JSON files and the maths runs in the page.

## Results from the shipped training run

| Model | Test accuracy | Notes |
| --- | --- | --- |
| Digit CNN (35,914 parameters) | 99.17% | 357 of 360 test digits, macro F1 99.16% |
| Naive Bayes (spam) | 98.48% | spam recall 91.28%, precision 97.14% |
| Linear SVM (spam) | 98.39% | spam recall 89.93%, precision 97.81% |

These come from `public/models/metrics.json`, which `ml/train.py` writes. The first version of the CNN, trained exactly as in my internship report (no augmentation), scored 98.06%. I then changed the training so that hand-drawn digits work: the 1,293 fitting images are augmented 30 times (small rotations, scaling, shear, shifts, stroke thickness) and 2,600 synthetic stroke-drawn digits are added (`ml/strokes.py`, 26 hand-writing styles rendered the way the UCI bitmaps were made). Validation and test images are never augmented, and the 360 test images are the same as before. The spam numbers differ slightly from the report because the dataset file I could download has 5,574 rows (4,827 ham, 747 spam).

## How it works

1. **Train in Python.** `ml/train.py` trains the CNN (TensorFlow/Keras) and the spam models (scikit-learn), evaluates them on a stratified 20% test split, and exports everything as JSON.
2. **Export JSON.** Weights, vocabulary, idf values, stop words, metrics and sample inputs go to `public/models` and `public/data`. They are committed, so hosting needs no Python.
3. **Infer in the browser.** `lib/digitCnn.ts` is a hand-written forward pass (conv, ReLU, max-pool, flatten, dense, softmax). `lib/spam.ts` reimplements scikit-learn's tokenising, n-grams, TF-IDF and both classifiers. `lib/imagePrep.ts` turns a photo into an 8×8 input. The JSON is fetched lazily on first use and is not part of the JS bundle.

`npm run test:parity` loads the exported files and checks the TypeScript against reference outputs saved by the training script: digit probabilities within 1e-4 and identical classes on all 360 test images, spam labels identical and scores within 1e-4 on all 1,115 test messages.

## Run it

```bash
npm install
npm run dev          # http://localhost:3000
npm run lint
npm run build
npm run test:parity
```

## Retrain

```bash
cd ml
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python train.py
```

This overwrites the files in `public/models` and `public/data` and `ml/reference.json`. The spam data is `ml/data/sms.tsv` (the SMS Spam Collection, tab separated, label then text). Commit the regenerated files, then run `npm run test:parity`.

## Deploy to Vercel

Import the GitHub repository in Vercel, keep the framework preset as Next.js, leave the build settings alone and add no environment variables. `npm install && npm run build` is all it needs.

## Limitations

- The digits are 8×8 UCI images, not 28×28 MNIST. Open-top 4s and other unusual styles are still the likeliest to be misread. Photos get squeezed to 8×8, so neat, thick, centred digits work best and messy handwriting is often wrong. Below 60% confidence the app says "Not sure".
- Spam recall is about 90%, so roughly 1 in 10 spam messages gets through. The data is English SMS from the 2000s; email, modern phishing and other languages are out of scope.
- The test sets are small (360 digits, 149 spam messages), so differences of a point between models are mostly noise.
- The image preparation step (auto-invert, crop, thicken, centre) is hand-tuned. `npm run` scripts `scripts/prep-check.ts` and `scripts/draw-check.ts` check it on fake photos of the test digits (99%) and on stroke-drawn digits (65 of 65). They are sanity checks, not benchmarks: real photos will do worse.

More notes for study and interviews are in `docs/`.
