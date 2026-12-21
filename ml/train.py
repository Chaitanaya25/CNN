"""Train the digit CNN and the spam classifiers, then export everything the
web app needs as JSON.

Run from the ml/ folder:  python train.py
Outputs: ../public/models/*.json, ../public/data/*.json, reference.json
"""
import csv
import json
import os
import random
import re
from pathlib import Path

SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
from scipy import ndimage as ndi
from strokes import make as make_strokes
from sklearn.datasets import load_digits
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

random.seed(SEED)
np.random.seed(SEED)
tf.keras.utils.set_random_seed(SEED)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODELS = ROOT / "public" / "models"
DATA = ROOT / "public" / "data"
MODELS.mkdir(parents=True, exist_ok=True)
DATA.mkdir(parents=True, exist_ok=True)


# Keep explicit messages out of the public example chips (they stay in training).
EXPLICIT = re.compile(
    r"cock|sex|horny|pussy|fuck|dick|nude|naked|xxx|slut|boob|shag|wank|fanny|"
    r"bitch|shit|\bcum\b|adult|orgasm|erotic|lick|porn|girls?\b|chat|dating|date\b|lonely|hubby|wife",
    re.I)


def r6(a):
    """Round to 6 decimals, return nested python lists."""
    return np.round(np.asarray(a, dtype=np.float64), 6).tolist()


def dump(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, separators=(",", ":"))
    print(f"wrote {path.relative_to(ROOT)}  ({path.stat().st_size / 1024:.1f} KB)")


# --------------------------------------------------------------------------
# 1. Digit CNN
# --------------------------------------------------------------------------
def train_digits():
    from tensorflow import keras
    from tensorflow.keras import layers

    digits = load_digits()
    X_raw = digits.images.astype(np.float32)  # (1797, 8, 8), values 0..16
    y = digits.target
    X = (X_raw / 16.0)[..., None]  # (1797, 8, 8, 1)

    idx = np.arange(len(y))
    X_tr, X_te, y_tr, y_te, i_tr, i_te = train_test_split(
        X, y, idx, test_size=0.2, stratify=y, random_state=SEED)
    print(f"digits: train {len(y_tr)}, test {len(y_te)}")

    # 10% of the training split is held out (un-augmented) for validation, as validation_split=0.1 did.
    n_val = int(round(len(y_tr) * 0.1))
    X_fit, y_fit = X_tr[:-n_val], y_tr[:-n_val]
    X_val, y_val = X_tr[-n_val:], y_tr[-n_val:]

    # Light augmentation of the fitting images only (never val or test): small rotations, scale,
    # shear, 1px shifts and stroke thickening. Hand-drawn digits are far more varied than the
    # 1,437 scanned ones; without this, an open-top 4 drawn on a phone gets read as a 9.
    rng = np.random.default_rng(SEED)
    COPIES = 30

    def augment(img):
        a = rng.uniform(-0.25, 0.25)
        sx, sy, sh = rng.uniform(0.8, 1.25), rng.uniform(0.85, 1.15), rng.uniform(-0.2, 0.2)
        m = np.array([[np.cos(a) / sy, -np.sin(a) / sy + sh], [np.sin(a) / sx, np.cos(a) / sx]])
        c = np.array([3.5, 3.5])
        out = ndi.affine_transform(img, m, offset=c - m @ c + rng.uniform(-1, 1, 2), order=1, mode="constant")
        r = rng.random()
        if r < 0.30:
            out = ndi.grey_dilation(out, size=(2, 2))
        elif r < 0.45:
            out = ndi.gaussian_filter(out, 0.5)
        mx = out.max()
        return (out / mx if mx > 0 else out).clip(0, 1).astype(np.float32)

    # Plus synthetic stroke-drawn digits (see strokes.py): 26 hand-written styles, rendered the
    # same way the UCI digits were produced (32x32 bitmap, 4x4 block sums).
    SYN_PER_STYLE = 100
    X_syn, y_syn = make_strokes(rng, SYN_PER_STYLE)
    X_aug = np.concatenate([X_fit] + [np.stack([augment(i[..., 0])[..., None] for i in X_fit]) for _ in range(COPIES)] + [X_syn])
    y_aug = np.concatenate([y_fit] * (COPIES + 1) + [y_syn])
    print(f"digits: fitting on {len(y_aug)} images ({len(y_fit)} real + {COPIES} augmented copies + {len(y_syn)} synthetic), validating on {n_val}")

    model = keras.Sequential([
        layers.Input(shape=(8, 8, 1)),
        layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(10, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    n_params = model.count_params()
    assert n_params == 35914, n_params
    hist = model.fit(X_aug, y_aug, epochs=30, batch_size=32,
                     validation_data=(X_val, y_val), verbose=2, shuffle=True)

    probs = model.predict(X_te, verbose=0).astype(np.float64)
    pred = probs.argmax(1)
    acc = accuracy_score(y_te, pred)
    print(f"digit test accuracy: {acc:.4f}")

    # ---- export weights (layer list, Keras layouts) ----
    wl = {l.name: l.get_weights() for l in model.layers if l.get_weights()}
    names = [l.name for l in model.layers]
    convs = [n for n in names if n.startswith("conv2d")]
    denses = [n for n in names if n.startswith("dense")]
    layer_list = [
        {"type": "conv2d", "filters": 32, "kernel": [3, 3], "padding": "same",
         "activation": "relu", "inputShape": [8, 8, 1], "outputShape": [8, 8, 32],
         "kernelWeights": r6(wl[convs[0]][0]), "bias": r6(wl[convs[0]][1])},
        {"type": "maxpool2d", "pool": [2, 2], "outputShape": [4, 4, 32]},
        {"type": "conv2d", "filters": 64, "kernel": [3, 3], "padding": "same",
         "activation": "relu", "inputShape": [4, 4, 32], "outputShape": [4, 4, 64],
         "kernelWeights": r6(wl[convs[1]][0]), "bias": r6(wl[convs[1]][1])},
        {"type": "maxpool2d", "pool": [2, 2], "outputShape": [2, 2, 64]},
        {"type": "flatten", "outputShape": [256]},
        {"type": "dense", "units": 64, "activation": "relu",
         "kernelWeights": r6(wl[denses[0]][0]), "bias": r6(wl[denses[0]][1])},
        {"type": "dropout", "rate": 0.3, "note": "inactive at inference"},
        {"type": "dense", "units": 10, "activation": "softmax",
         "kernelWeights": r6(wl[denses[1]][0]), "bias": r6(wl[denses[1]][1])},
    ]
    dump(MODELS / "digit_cnn.json", {
        "format": {
            "description": "Keras Sequential CNN for 8x8 grayscale digits. Run layers in order.",
            "input": "8x8 image, row-major, pixel = raw UCI value (0..16) divided by 16, so 0..1; shape (8,8,1) NHWC",
            "conv2d_kernel": "HWIO: kernelWeights[kh][kw][inChannel][outChannel] (nested lists). bias[outChannel]. padding 'same' (zero pad, stride 1)",
            "dense_kernel": "kernelWeights[in][out] (nested lists), output = input @ kernel + bias",
            "flatten_order": "NHWC row-major: index = (y * W + x) * C + c, same as Keras Flatten with channels_last",
            "maxpool2d": "2x2, stride 2, valid",
            "dropout": "ignored at inference",
            "output": "softmax over 10 classes, index = digit",
            "floats": "rounded to 6 decimals",
        },
        "inputShape": [8, 8, 1], "classes": list(range(10)),
        "trainableParams": int(n_params), "layers": layer_list,
    })

    # ---- samples + reference ----
    samples = [{"id": int(k), "pixels": X_raw[i].astype(int).tolist(),
                "label": int(y[i]), "pred": int(p)}
               for k, (i, p) in enumerate(zip(i_te, pred))]
    dump(DATA / "digit_samples.json", samples)

    prec = precision_score(y_te, pred, average="macro")
    rec = recall_score(y_te, pred, average="macro")
    f1 = f1_score(y_te, pred, average="macro")
    metrics = {
        "dataset": "scikit-learn UCI digits (8x8, 1797 images)",
        "train": int(len(y_tr)), "test": int(len(y_te)),
        "validationSplit": 0.1, "validation": int(n_val), "epochs": 30, "batchSize": 32,
        "augmentation": {"copies": COPIES, "synthetic": int(len(y_syn)), "fitImages": int(len(y_aug)),
                         "what": "rotation +-14 deg, x/y scale, shear, 1px shift, stroke thickening or blur; training images only"},
        "trainableParams": int(n_params),
        "accuracy": float(acc), "macroPrecision": float(prec),
        "macroRecall": float(rec), "macroF1": float(f1),
        "confusionMatrix": confusion_matrix(y_te, pred, labels=list(range(10))).tolist(),
        "history": {k: [float(v) for v in hist.history[k]]
                    for k in ("accuracy", "val_accuracy", "loss", "val_loss")},
    }
    ref = {"digitInputs": [s["pixels"] for s in samples],
           "digitProbs": np.round(probs, 8).tolist(),
           "digitPred": pred.tolist()}
    return metrics, ref


# --------------------------------------------------------------------------
# 2. Spam
# --------------------------------------------------------------------------
def load_sms():
    path = HERE / "data" / "sms.tsv"
    rows = []
    with open(path, encoding="utf-8", newline="") as f:
        for rec in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            if len(rec) < 2:
                continue
            label, text = rec[0].strip().lower(), "\t".join(rec[1:]).strip()
            if label in ("ham", "spam") and text:
                rows.append((label, text))
    return rows


def train_spam():
    rows = load_sms()
    texts = [t for _, t in rows]
    y = np.array([1 if l == "spam" else 0 for l, _ in rows])
    print(f"sms: {len(y)} rows, {int(y.sum())} spam")

    idx = np.arange(len(y))
    t_tr, t_te, y_tr, y_te, i_tr, i_te = train_test_split(
        texts, y, idx, test_size=0.2, stratify=y, random_state=SEED)

    vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", min_df=2)
    Xtr = vec.fit_transform(t_tr)
    Xte = vec.transform(t_te)
    print(f"vocab size {len(vec.vocabulary_)}")

    nb = MultinomialNB(alpha=0.1).fit(Xtr, y_tr)
    svm = LinearSVC(C=1.0, random_state=SEED).fit(Xtr, y_tr)

    nb_pred = nb.predict(Xte)
    svm_pred = svm.predict(Xte)
    nb_joint = nb.predict_joint_log_proba(Xte)
    svm_dec = svm.decision_function(Xte)

    def block(pred):
        return {"accuracy": float(accuracy_score(y_te, pred)),
                "precision": float(precision_score(y_te, pred, pos_label=1)),
                "recall": float(recall_score(y_te, pred, pos_label=1)),
                "f1": float(f1_score(y_te, pred, pos_label=1)),
                "confusionMatrix": confusion_matrix(y_te, pred, labels=[0, 1]).tolist()}
    mb, ms = block(nb_pred), block(svm_pred)
    print("NB ", {k: round(v, 4) for k, v in mb.items() if k != "confusionMatrix"})
    print("SVM", {k: round(v, 4) for k, v in ms.items() if k != "confusionMatrix"})

    vocab = {t: int(i) for t, i in vec.vocabulary_.items()}
    dump(MODELS / "spam.json", {
        "format": {
            "description": "TF-IDF + Multinomial NB + Linear SVM, mirroring scikit-learn.",
            "pipeline": "lowercase -> findall(tokenPattern) -> drop stopWords -> unigrams + bigrams (joined by a space) from the filtered list -> counts for terms in vocabulary -> count * idf -> L2 normalise",
            "classes": "index 0 = ham, index 1 = spam",
            "nb": "joint[c] = classLogPrior[c] + sum_i x[i] * featureLogProb[c][i]; probability = softmax(joint)",
            "svm": "decision = sum_i x[i] * coef[i] + intercept; spam if decision > 0",
            "floats": "rounded to 6 decimals",
        },
        "classes": ["ham", "spam"],
        "tokenizer": {"lowercase": True, "tokenPattern": r"(?u)\b\w\w+\b",
                      "ngramRange": [1, 2], "stopWordsBeforeNgrams": True},
        "stopWords": sorted(ENGLISH_STOP_WORDS),
        "vocabulary": vocab,
        "idf": r6(vec.idf_),
        "nb": {"alpha": 0.1, "classLogPrior": r6(nb.class_log_prior_),
               "featureLogProb": r6(nb.feature_log_prob_)},
        "svm": {"C": 1.0, "coef": r6(svm.coef_[0]), "intercept": float(round(svm.intercept_[0], 6))},
    })

    # ---- sample messages ----
    maxlen = 260
    wrong = [int(k) for k in range(len(y_te))
             if (nb_pred[k] != y_te[k] or svm_pred[k] != y_te[k]) and len(t_te[k]) <= maxlen
             and not EXPLICIT.search(t_te[k])]
    rng = random.Random(SEED)
    chosen = []
    for want, lab in ((3, 1), (3, 0)):  # misses first: up to 3 per class
        pool = [k for k in wrong if y_te[k] == lab]
        rng.shuffle(pool)
        chosen += pool[:min(2, want)]
    for lab in (1, 0):
        have = sum(1 for k in chosen if y_te[k] == lab)
        pool = [k for k in range(len(y_te)) if y_te[k] == lab and k not in chosen
                and 40 <= len(t_te[k]) <= 200 and not EXPLICIT.search(t_te[k]) and nb_pred[k] == y_te[k] == svm_pred[k]]
        rng.shuffle(pool)
        chosen += pool[:6 - have]
    rng.shuffle(chosen)
    names = ["ham", "spam"]
    spam_samples = [{"id": int(k), "text": t_te[k], "label": names[y_te[k]],
                     "nb": names[nb_pred[k]], "svm": names[svm_pred[k]]} for k in chosen]
    dump(DATA / "spam_samples.json", spam_samples)

    metrics = {
        "dataset": "SMS Spam Collection",
        "counts": {"total": int(len(y)), "spam": int(y.sum()),
                   "ham": int(len(y) - y.sum()), "train": int(len(y_tr)),
                   "test": int(len(y_te)), "vocabulary": len(vocab)},
        "nb": mb, "svm": ms,
    }
    ref = {"spamTexts": list(t_te), "spamLabels": y_te.tolist(),
           "nbJoint": np.round(nb_joint, 8).tolist(),
           "nbPred": nb_pred.tolist(),
           "svmDecision": np.round(svm_dec, 8).tolist(),
           "svmPred": svm_pred.tolist()}
    return metrics, ref


def main():
    dm, dref = train_digits()
    sm, sref = train_spam()
    dump(MODELS / "metrics.json", {"digits": dm, "spam": sm})
    dump(HERE / "reference.json", {**dref, **sref})


if __name__ == "__main__":
    main()
