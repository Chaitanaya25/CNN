# Study notes

Topics to know well for this project, with the short version of each.

## 1. Convolutional neural networks
A convolution slides a small kernel (here 3×3) over the image and computes a weighted sum at each position, so one set of weights detects one pattern everywhere. Stacked layers go from edges to strokes to digit parts. ReLU (max(0,x)) adds non-linearity. Max-pooling keeps the largest value in each window, which shrinks the map and tolerates small shifts. The classifier head (Flatten, Dense 64, Dropout, Dense 10 with softmax) turns features into class probabilities.

## 2. Conv and pool arithmetic (this model)
- Input 8×8×1.
- Conv 3×3, 32 filters, `same` padding: output 8×8×32. Parameters: 3·3·1·32 + 32 = 320.
- MaxPool 2×2: 4×4×32.
- Conv 3×3, 64 filters, `same`: 4×4×64. Parameters: 3·3·32·64 + 64 = 18,496.
- MaxPool 2×2: 2×2×64.
- Flatten: 256. Dense 64: 256·64 + 64 = 16,448.
- Dense 10: 64·10 + 10 = 650.
- Total: 320 + 18,496 + 16,448 + 650 = **35,914**.
Output size with padding p, kernel k, stride s: floor((n + 2p − k)/s) + 1. `same` with stride 1 keeps n.

## 3. Softmax, cross-entropy, Adam, dropout
Softmax turns scores into probabilities that sum to 1. Sparse categorical cross-entropy is −log(probability of the true class), with integer labels. Adam adapts the step size per weight using running averages of the gradient and its square. Dropout randomly zeroes 30% of the Dense-64 outputs during training only, which reduces overfitting; at inference it does nothing.

## 4. Train, validation, test
Training data fits the weights. Validation (10% of train, via `validation_split`) is watched during training. The test set (20%, stratified, `random_state=42`) is touched once at the end. Stratified means each class keeps its proportion in both parts.

## 5. TF-IDF
Term frequency counts a term in a message. Inverse document frequency, with scikit-learn's smoothing, is ln((1+n)/(1+df)) + 1, so rare terms weigh more. Each message vector is then scaled to unit length (L2), so long and short messages are comparable. We use unigrams and bigrams, drop English stop words first (before bigrams are built), and keep terms that appear in at least 2 messages.

## 6. Naive Bayes vs linear SVM
Multinomial Naive Bayes assumes terms are independent given the class and scores a message by class log-prior plus the sum of feature log-probabilities. It is fast, works with little data, and its probabilities are overconfident. A linear SVM finds the hyperplane with the widest margin between classes; its output is a signed distance, not a probability. Both are linear in the TF-IDF features, which is why the browser code is a dot product for each.

## 7. Imbalance and why recall matters
About 13% of messages are spam, so "always ham" scores about 87% accuracy. Precision = TP/(TP+FP): of messages flagged, how many were really spam. Recall = TP/(TP+FN): of real spam, how many were caught. For spam, FN means junk in the inbox and FP means a real message lost. Report both, plus the confusion matrix.

## 8. Macro averages
For the 10 digits, macro precision/recall/F1 compute each class separately and average them without weighting by class size.

## 9. How browser inference matches Python
- Weights are exported at 6 decimals in Keras layouts (conv kernels HWIO, dense kernels in×out) and Flatten uses NHWC order.
- The spam tokeniser is a maximal run of 2+ word characters, lowercased; JS `\w` is ASCII only, so the code uses unicode letter and digit classes.
- The training script saves reference outputs. `npm run test:parity` compares them with the TypeScript implementation on every test example.

## 10. Augmentation and synthetic data
Data augmentation creates altered copies of training images (small rotations, scaling, shear, shifts, thicker or blurrier strokes) so the network sees more variety than the original 1,437 scans. It must be applied to fitting data only, never to validation or test data. This project also adds synthetic stroke-drawn digits, rendered the same way the UCI bitmaps were made (fit into 32×32, sum 4×4 blocks), to cover styles such as the open-top 4. The result is a model that handles hand-drawn input better, at the cost that the training set is no longer purely the UCI scans.

## 11. Image preparation
The CNN was trained on bright strokes on a dark background, 8×8. A photo is greyscaled, auto-inverted (if the border is brighter than the strokes), contrast-stretched (2nd to 98th percentile), cropped to the strokes, area-averaged down so the longest side is 8 pixels, and centred. This is the weakest link: the model is only ever as good as the 8×8 picture it is given.
