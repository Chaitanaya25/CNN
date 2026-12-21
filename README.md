<div align="center">

# Digit and Spam Lab

**Two small machine-learning models that run entirely in your browser.**
Read handwritten digits. Catch spam messages. No server, no uploads.

[![Live demo](https://img.shields.io/badge/live%20demo-digit--and--spam--lab.vercel.app-c13a22?style=for-the-badge)](https://digit-and-spam-lab.vercel.app)

![Next.js](https://img.shields.io/badge/Next.js-16-16161a?logo=nextdotjs&logoColor=white)
![React](https://img.shields.io/badge/React-19-16161a?logo=react&logoColor=61dafb)
![TypeScript](https://img.shields.io/badge/TypeScript-strict-16161a?logo=typescript&logoColor=3178c6)
![Tailwind](https://img.shields.io/badge/Tailwind-4-16161a?logo=tailwindcss&logoColor=38bdf8)
![TensorFlow](https://img.shields.io/badge/trained%20with-TensorFlow%20%2F%20Keras-16161a?logo=tensorflow&logoColor=ff6f00)
![scikit-learn](https://img.shields.io/badge/scikit--learn-spam%20models-16161a?logo=scikitlearn&logoColor=f7931e)
![Backend](https://img.shields.io/badge/backend-none-c13a22)

</div>

---

## What it is

This project came out of my one-month AI internship at **Codec Technologies India** (18 Nov to 18 Dec 2026). The internship produced two small models. This repository turns them into a web app anyone can use, with the maths for both models written by hand in TypeScript so they run in the page.

| | |
| --- | --- |
| **01 Digit reader** | A convolutional network that recognises handwritten digits. Upload a photo, draw one with your finger or mouse, or pick a test image. It shows the top guess, a probability bar for every digit and the 8×8 grid the model actually saw. |
| **02 Spam check** | Paste an SMS. Naive Bayes and a linear SVM each give a verdict side by side, with the words that pushed the decision highlighted. |
| **03 Results** | The real test-set numbers: accuracy, precision, recall, F1, confusion matrices and training curves, all read from the exported metrics file. |

Works on phones and desktops. Pictures and text never leave your device.

## Results

| Model | Test accuracy | Detail |
| --- | --- | --- |
| Digit CNN, 35,914 parameters | **99.17%** | 357 of 360 test digits, macro F1 99.16% |
| Naive Bayes (spam) | **98.48%** | spam recall 91.28%, precision 97.14% |
| Linear SVM (spam) | **98.39%** | spam recall 89.93%, precision 97.81% |

Every number comes from `public/models/metrics.json`, which the training script writes. The app never hard-codes a metric.

**About the 99.17%.** The CNN as first trained for the internship report (no augmentation) scored 98.06%. To make hand-drawn digits work, especially open-top 4s that were being read as 9, I changed the training: the 1,293 fitting images are augmented 30 times (small rotations, scaling, shear, shifts, stroke thickness) and 2,600 synthetic pen-stroke digits are added. Validation and test images are never augmented, and the 360 test images are unchanged.

## How it works

```
  ml/train.py                public/models/*.json              browser
┌──────────────────┐        ┌────────────────────┐      ┌────────────────────────┐
│ train CNN (Keras)│  JSON  │ digit_cnn.json     │ fetch│ lib/digitCnn.ts        │
│ train NB + SVM   ├───────►│ spam.json          ├─────►│ lib/spam.ts            │
│ (scikit-learn)   │ export │ metrics.json       │ lazy │ lib/imagePrep.ts       │
└──────────────────┘        └────────────────────┘      └────────────────────────┘
```

1. **Train in Python.** `ml/train.py` trains both models, evaluates on a stratified 20% test split and exports weights, vocabulary, idf values, metrics and sample inputs as JSON.
2. **Commit the JSON.** The exported files live in `public/`, so hosting needs no Python.
3. **Infer in the browser.** `lib/digitCnn.ts` is a hand-written forward pass: convolution, ReLU, max-pool, flatten, dense, softmax. `lib/spam.ts` reimplements scikit-learn's tokenising, n-grams, TF-IDF and both classifiers. `lib/imagePrep.ts` turns a photo into an 8×8 input: auto-invert, crop, thicken, scale, centre.

**Parity test.** `npm run test:parity` loads the exported files and compares the TypeScript against reference outputs saved by Python. Digit probabilities match within 1e-4 with the same class on all 360 test images. Spam labels are identical on all 1,115 test messages, with scores within 1e-4.

### The models

**Digit CNN.** Trained on the scikit-learn UCI digits (1,797 images, 8×8, pixels 0 to 16).

```
Input 8×8×1 → Conv 32 → MaxPool → Conv 64 → MaxPool → Flatten → Dense 64 → Dropout 0.3 → Dense 10
Adam, 30 epochs, batch size 32
```

**Spam classifiers.** TF-IDF (1 to 2 word n-grams, English stop words, `min_df=2`) feeding Multinomial Naive Bayes (alpha 0.1) and a Linear SVM (C=1). Data: SMS Spam Collection, 5,574 messages (4,827 ham, 747 spam).

## Project layout

```
app/          Next.js pages: home and results
components/   DigitReader, DrawPad, SpamCheck, charts (hand-written SVG)
lib/          CNN, spam model, image prep, model loading
ml/           Python training code, stroke generator, dataset
public/       exported models, metrics and sample data
scripts/      parity test and image-prep sanity checks
docs/         study notes, interview Q&A, project context
```

## Run it locally

```bash
npm install
npm run dev
```

Open http://localhost:3000. Other scripts:

```bash
npm run lint
npm run build
npm run test:parity
```

## Retrain the models

```bash
cd ml
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python train.py
```

This overwrites the files in `public/models`, `public/data` and `ml/reference.json`. Commit them, then run `npm run test:parity`.

## Deploy

Import the repository into Vercel, keep the Next.js preset and add no environment variables. `npm install && npm run build` is all it needs.

## Limitations

- The digits are 8×8 UCI images, not 28×28 MNIST. Photos get squeezed to 8×8, so neat, thick, centred digits work best. Unusual styles can still be misread, and below 60% confidence the app says "Not sure".
- Spam recall is about 90%, so roughly 1 in 10 spam messages gets through. The data is English SMS from the 2000s, so email, modern phishing and other languages are out of scope.
- The test sets are small (360 digits, 149 spam messages), so differences of a point between models are mostly noise.
- The image-prep checks (`scripts/prep-check.ts`, `scripts/draw-check.ts`) are sanity checks on fake photos and stroke-drawn digits, not benchmarks. Real photos will do worse.

## Docs

- [`docs/STUDY.md`](docs/STUDY.md): the ideas behind both models
- [`docs/INTERVIEW_QA.md`](docs/INTERVIEW_QA.md): 26 interview questions with answers
- [`docs/CONTEXT.md`](docs/CONTEXT.md): project background and decisions

## Author

**Chaitanaya Srivastava**, B.Tech CSE (Data Science), Galgotias University.
AI internship at Codec Technologies India, 18 Nov to 18 Dec 2026.
