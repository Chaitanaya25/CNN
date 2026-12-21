# Interview questions about this project

Numbers are from the shipped run (`public/models/metrics.json`).

**1. Summarise the project in 30 seconds.**
Two small models from my internship: a CNN for handwritten digits (98.06% on 360 held-out images) and a TF-IDF spam classifier with Naive Bayes and a linear SVM (about 98.4% accuracy). I trained them in Python, exported the weights to JSON, and rewrote inference in TypeScript so the whole thing runs in the browser with no backend.

**2. Why the UCI 8×8 digits and not MNIST?**
It is what the internship brief used, it trains in seconds on a CPU, and it makes the architecture easy to reason about (35,914 parameters). The cost is that it is an easier, tiny problem, so I say plainly on the results page that 98% here is not comparable with MNIST.

**3. Walk through the CNN architecture and the parameter count.**
Conv 32 (320 params), pool, Conv 64 (18,496), pool, flatten to 256, Dense 64 (16,448), dropout 0.3, Dense 10 (650). Total 35,914. Shapes go 8×8×1, 8×8×32, 4×4×32, 4×4×64, 2×2×64, 256.

**4. Why not host TensorFlow?**
Vercel serverless functions are size-limited and TensorFlow is far too big, and a server would also mean users' images leave their device. These models are small enough that a hand-written forward pass in the browser is fast and private. The 330 KB weights file is fetched on first use.

**5. How did you verify the browser matches Python?**
The training script saves reference outputs for every test example. `npm run test:parity` runs the TypeScript on the same inputs and requires digit probabilities within 1e-4 with identical classes on all 360 images, and spam scores within 1e-4 with identical labels on all 1,115 messages. Current max differences are about 1e-5 for the CNN and 3e-6 for spam.

**6. What caused the risk of mismatch, and where did you look?**
Weight layouts (HWIO kernels, NHWC flatten order), tokenisation (sklearn's regex versus JavaScript's ASCII-only `\w`), stop-word removal happening before bigrams, idf smoothing, L2 normalisation, and rounding weights to 6 decimals.

**7. Why does the SVM have fewer false alarms than Naive Bayes here?**
On this test set the SVM flagged 3 real messages and Naive Bayes 4 (precision 97.81% vs 97.14%), but the SVM missed more spam (recall 89.93% vs 91.28%). The SVM optimises a margin and does not assume independent terms, so it is less swayed by many weak spammy words adding up. The gap is one message, so I would not claim it generalises without repeated splits.

**8. Why is accuracy misleading for spam?**
About 13% of messages are spam, so always answering "ham" gets about 87%. Precision and recall for the spam class show what the filter does. About 1 in 10 spam messages still gets through.

**9. Which matters more, precision or recall?**
It depends on the cost. Losing a real message (false positive) is usually worse than seeing some junk, which argues for high precision; a security team might choose recall. I report both and let the confusion matrices show the trade.

**10. Why TF-IDF with bigrams and `min_df=2`?**
Bigrams capture phrases like "call now" or "txt stop". `min_df=2` removes terms seen once, which cuts the vocabulary to 7,234 and removes noise that cannot generalise.

**11. Why Naive Bayes on TF-IDF features, which are not counts?**
Multinomial NB formally expects counts, but it works on TF-IDF in practice and that is what the brief specified. Its probabilities are overconfident, so I present the SVM score as a score and not a probability.

**12. How do you show why a message was flagged?**
For each model, each present term contributes weight × tf-idf: for the SVM the coefficient, for Naive Bayes the difference of the two classes' log-probabilities. I show the top six and highlight those words in the message.

**13. What does Dropout do and why is it off in the browser?**
During training it randomly zeroes 30% of activations to reduce co-adaptation. At inference the full network is used (Keras rescales during training, so nothing changes at test time), so the browser code simply skips it.

**14. How does a photo become a model input?**
Greyscale, estimate the background from the border and auto-invert if strokes are darker, stretch contrast between the 2nd and 98th percentiles, find the stroke bounding box, area-average it so its longest side is 8 pixels, and centre it using the centre of mass blended with the box centre.

**15. You deviated from "scale to about 7 pixels". Why?**
I tested it. I turned the 360 test digits into larger dark-on-light images, ran them through the preparation and the CNN, and compared variants. Scaling to 7 with padding recovered only 26% of labels, 8 pixels with no padding about 86%, and blending the centre of mass with the box centre about 94%. UCI digits touch the frame, so a smaller, padded digit looks different from training data.

**16. How honest is that 94%?**
It is a sanity check on synthetic upscaled versions of the dataset's own images, not a benchmark on real photos. Real handwriting photos will do worse, which is why the UI says so and shows "Not sure" below 60% confidence.

**17. What are the main weaknesses of the digit model?**
Tiny input resolution, small training set (1,437 images), no data augmentation, and a distribution shift between 8×8 UCI scans and phone photos. The confusion matrix shows its few mistakes are on 8s.

**18. How would you improve it?**
Augment with shifts and rotations, train on a larger dataset such as MNIST resized or a mixture, calibrate probabilities, and evaluate on real photos I collect and label myself.

**19. How did you keep results reproducible?**
Seeds for Python, NumPy and TensorFlow; `random_state=42` for splits; pinned configuration in the script. The shipped numbers come from a script run, never typed by hand, and the app reads them from `metrics.json`.

**20. What would go wrong with email or non-English text?**
The vocabulary comes from English SMS, so most words in an email are unknown and the vector is nearly empty. The app reports when none of the words are known, but it cannot fix the mismatch.

**21. How is the confusion matrix useful here?**
For digits it shows which classes get confused (three 8s predicted as 1, for example). For spam it separates the two error types that accuracy hides.

**22. Why a custom SVG chart rather than a chart library?**
The charts are a few polylines and a grid. Hand-written SVG renders on the server, adds no JavaScript to the page, and keeps the bundle small.

**23. How is the app deployed?**
Static Next.js pages plus JSON in `public/`. Vercel runs `npm install && npm run build`. No environment variables, database or API routes, and the generated model files are committed.

**24. What is the one thing you would double-check before trusting these numbers?**
Repeat the split with several seeds or use cross-validation, because 360 digits and 149 spam test messages give wide error bars.
