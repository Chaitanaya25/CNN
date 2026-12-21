# Material for the project report and PPT

All numbers below come from `public/models/metrics.json` and the test scripts in this repo. Nothing is rounded up.

## 1. Project summary (one paragraph)

Digit and Spam Lab packages two models from the Codec Technologies India AI internship (18 Nov to 18 Dec 2026) as a web app. A convolutional neural network reads handwritten digits, and TF-IDF with Naive Bayes and a linear SVM flags spam SMS. Both models are trained in Python, exported as JSON and run in the browser with hand-written TypeScript, so there is no backend and no user data leaves the device. Live: https://digit-and-spam-lab.vercel.app

## 2. Datasets

| | Digits | Spam |
| --- | --- | --- |
| Source | scikit-learn UCI digits | SMS Spam Collection |
| Size | 1,797 images, 8×8, pixel values 0 to 16 | 5,574 messages (4,827 ham, 747 spam) |
| Split | 80/20 stratified, random_state=42 | 80/20 stratified |
| Train / test | 1,437 / 360 | 4,459 / 1,115 |
| Extra | 10% of train (144) held out as validation | vocabulary 7,234 terms |

## 3. Model details

**Digit CNN (35,914 trainable parameters)**

| Layer | Setting |
| --- | --- |
| Input | 8×8×1, pixels divided by 16 |
| Conv2D + ReLU | 32 filters, 3×3, same padding |
| MaxPool | 2×2 |
| Conv2D + ReLU | 64 filters, 3×3, same padding |
| MaxPool | 2×2 |
| Flatten, Dense + ReLU | 64 units |
| Dropout | 0.3 |
| Dense + softmax | 10 classes |

Adam optimiser, 30 epochs, batch size 32, categorical cross-entropy.

**Training data for the shipped model:** 1,293 real fitting images, augmented 30 times (rotation up to ±14°, x/y scale, shear, 1 px shift, stroke thickening or blur) plus 2,600 synthetic pen-stroke digits = 42,683 fitting images. Validation and test images are never augmented.

**Spam models:** TF-IDF (1 to 2 word n-grams, English stop words, `min_df=2`) with Multinomial Naive Bayes (alpha 0.1) and a Linear SVM (C=1).

## 4. Results

### Headline table

| Model | Accuracy | Precision | Recall | F1 |
| --- | --- | --- | --- | --- |
| Digit CNN (macro average) | 99.17% | 99.20% | 99.15% | 99.16% |
| Naive Bayes (spam class) | 98.48% | 97.14% | 91.28% | 94.12% |
| Linear SVM (spam class) | 98.39% | 97.81% | 89.93% | 93.71% |

### Digit CNN, per class (360 test images)

| Digit | Test images | Precision | Recall | F1 |
| --- | --- | --- | --- | --- |
| 0 | 36 | 100.00% | 100.00% | 100.00% |
| 1 | 36 | 100.00% | 100.00% | 100.00% |
| 2 | 35 | 100.00% | 100.00% | 100.00% |
| 3 | 37 | 97.37% | 100.00% | 98.67% |
| 4 | 36 | 97.30% | 100.00% | 98.63% |
| 5 | 37 | 97.37% | 100.00% | 98.67% |
| 6 | 36 | 100.00% | 100.00% | 100.00% |
| 7 | 36 | 100.00% | 100.00% | 100.00% |
| 8 | 35 | 100.00% | 94.29% | 97.06% |
| 9 | 36 | 100.00% | 97.22% | 98.59% |

Only 3 of 360 test digits are wrong: one 8 read as 3, one 8 read as 5, one 9 read as 4.

### Training curves (final epoch)

| | Training | Validation |
| --- | --- | --- |
| Accuracy | 98.73% | 97.92% |
| Loss | 0.0360 | 0.0298 |

### Spam confusion matrices (rows actual, columns predicted; ham then spam)

| | Naive Bayes | Linear SVM |
| --- | --- | --- |
| Ham | 962 correct, 4 flagged as spam | 963 correct, 3 flagged as spam |
| Spam | 13 missed, 136 caught | 15 missed, 134 caught |

### Before and after augmentation (good slide)

| Version | UCI test accuracy | Drawn open-top 4 |
| --- | --- | --- |
| Plain training (as in the internship report) | 98.06% | read as 9 |
| Augmentation only | not shipped | about 70% of drawn 4s right |
| Augmentation + synthetic strokes (shipped) | **99.17%** | read as 4 |

## 5. Tests that exist in the repo

| Test | Command | What it proves | Result |
| --- | --- | --- | --- |
| Parity | `npm run test:parity` | The TypeScript models match Python on every test sample | Digits: all 360 classes identical, max probability difference about 1e-5. Spam: all 1,115 labels identical, max score difference 2.96e-6 (NB) and 1.64e-6 (SVM) |
| Photo-prep check | `npx tsx scripts/prep-check.ts` | UCI test digits turned into fake photos still read correctly | 357/360 direct, 358/360 (99.4%) through the image-prep step |
| Draw check | `npx tsx scripts/draw-check.ts` | Stroke-drawn digits at 5 brush sizes and several shapes, including a held-out 4 style never used in training | 65 of 65 (was 49 of 65 before the training change) |
| Lint | `npm run lint` | Code style and common errors | clean |
| Build | `npm run build` | Production build succeeds | passes, routes `/` and `/results` |
| Browser test | Playwright, phone and desktop-mode profiles | Drawing a 4 on a phone-sized screen gives 4, no page errors | passed |

Honest caveat for the report: the draw check is a small self-written test, not a real-handwriting benchmark. The test sets are small (360 digits, 149 spam messages), so one-point differences are mostly noise.

## 6. Architecture (for a diagram slide)

```
ml/train.py  ->  JSON in public/models  ->  browser
(Keras + scikit-learn)  (weights, vocab, metrics)  (digitCnn.ts, spam.ts, imagePrep.ts)
```

Image prep pipeline for photos: find background, auto-invert, stretch contrast, crop to the stroke, thicken to match training strokes, scale to 8×8, centre.

## 7. Tech stack

Next.js 16 (App Router), React 19, TypeScript, Tailwind 4, hand-written SVG charts, TensorFlow/Keras 3, scikit-learn, SciPy, deployed on Vercel. No backend, no database, no environment variables.

## 8. Suggested PPT outline (10 slides)

1. Title, name, university, internship, live URL
2. Problem and goal
3. Datasets (section 2 table)
4. Digit CNN architecture (section 3 table)
5. Spam pipeline (TF-IDF, NB, SVM)
6. Results: headline table and per-class digit table
7. Confusion matrices and training curves (screenshot the `/results` page)
8. Improvement story: 98.06% to 99.17%, the 4-versus-9 problem (section 4 last table)
9. Browser deployment and testing (sections 5 and 6), with a live demo screenshot
10. Limitations and future work (below), thank you

## 9. Limitations and future work

- 8×8 digits are low resolution, so photos get squeezed hard. Next step: train on MNIST (28×28).
- Spam recall is about 90%, so about 1 in 10 spam gets through. Next steps: more data, character n-grams, a threshold tuned for recall.
- English SMS from the 2000s only; no email, no modern phishing, no other languages.
- Real-handwriting accuracy is not measured. Next step: collect a small labelled set of real phone drawings.

## 10. Screenshots to take for the report

- Home page on desktop and on a phone
- Digit reader result for a drawn 4 showing the probability bars and the 8×8 grid
- Spam check with the highlighted words and both verdicts
- `/results` page: stat cards, confusion matrices, training curves
- Terminal output of `npm run test:parity`
