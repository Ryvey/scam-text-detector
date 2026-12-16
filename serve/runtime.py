"""CPU-only forward passes for the three trained models.

Use the exported float32 PyTorch weights directly. Read the transformer
one layer at a time and open only the selected training setup per request.
"""
from collections import Counter
from functools import lru_cache
import hashlib
import math
from pathlib import Path
import re

import numpy as np
from safetensors import safe_open
from safetensors.numpy import load_file
from tokenizers import Tokenizer

from scam_detector.links import without_links

BUNDLES = {"": "historical", "_updated_synth": "updated"}
ASSETS = {"tokenizer.json"} | {tag + end for tag in BUNDLES.values()
                               for end in (".safetensors", "-bert.safetensors")}
NAMES = ["baseline", "lstm", "bert"]


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint(token):
    return hashlib.sha256(token.encode("utf-8")).digest()


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -80, 80)))


@lru_cache(maxsize=1)
def small_models(folder, tag):
    weights = load_file(str(folder / (tag + ".safetensors")))
    maps = [{v.tobytes(): i for i, v in enumerate(weights.pop(k))} for k in ("terms", "tokens")]
    return weights, *maps


def logistic(text, weights, lookup):
    words = re.findall(r"(?u)\b\w\w+\b", text.lower())
    counts = Counter(words + [a + " " + b for a, b in zip(words, words[1:])])
    norm = raw = 0.0
    for gram, count in counts.items():
        index = lookup.get(fingerprint(gram))
        if index is not None:
            value = (1 + math.log(count)) * weights["idf"][index]
            norm += value * value
            raw += value * weights["coef"][index]
    return float(sigmoid(raw / (math.sqrt(norm) or 1) + weights["intercept"][0]))


def bilstm(text, weights, lookup):
    # Match the training-time vocabulary, including the backward pass over
    # trailing padding. Only the final max pool excludes padding.
    from scam_detector.lstm_tokens import tokenize, MAX_LEN
    ids = [lookup.get(fingerprint(t), 1) for t in tokenize(text)[:MAX_LEN]] or [1]
    x = weights["emb.weight"][ids + [0] * (MAX_LEN - len(ids))]
    pooled = []
    for reverse in (False, True):
        ext = "_reverse" if reverse else ""
        def param(key):
            return weights["lstm." + key + "_l0" + ext]
        a = x @ param("weight_ih").T + param("bias_ih") + param("bias_hh")
        recurrent = param("weight_hh")
        h = np.zeros(recurrent.shape[1], dtype=np.float32)
        cell = h.copy()
        best = np.full_like(h, -np.inf)
        for t in (reversed(range(MAX_LEN)) if reverse else range(len(ids))):
            i, forget, g, out = np.split(a[t] + recurrent @ h, 4)
            cell = sigmoid(forget) * cell + sigmoid(i) * np.tanh(g)
            h = sigmoid(out) * np.tanh(cell)
            if t < len(ids):
                best = np.maximum(best, h)
        pooled.append(best)
    return float(sigmoid((weights["out.weight"] @ np.concatenate(pooled) + weights["out.bias"])[0]))


@lru_cache(maxsize=1)
def tokenizer(folder):
    tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
    tok.no_padding()
    tok.enable_truncation(max_length=64)
    return tok


def softmax(x):
    exp = np.exp(x - x.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


def transformer(text, folder, tag):
    from scipy.special import erf
    ids = tokenizer(folder).encode(text).ids
    with safe_open(str(folder / (tag + "-bert.safetensors")), framework="numpy") as tensors:
        def linear(x, name):
            return x @ tensors.get_tensor(name + ".weight").T + tensors.get_tensor(name + ".bias")

        def norm(x, name):
            centered = x - x.mean(axis=-1, keepdims=True)
            z = centered / np.sqrt((centered ** 2).mean(axis=-1, keepdims=True) + 1e-12)
            return z * tensors.get_tensor(name + ".weight") + tensors.get_tensor(name + ".bias")

        e = "distilbert.embeddings."
        word = tensors.get_slice(e + "word_embeddings.weight")
        h = np.stack([word[i:i + 1][0] for i in ids])
        h += tensors.get_slice(e + "position_embeddings.weight")[:len(ids)]
        h = norm(h, e + "LayerNorm")
        for layer in range(6):
            base = f"distilbert.transformer.layer.{layer}."
            att = base + "attention."
            q, k, v = [linear(h, att + a + "_lin").reshape(len(ids), 12, 64).transpose(1, 0, 2)
                       for a in "qkv"]
            probabilities = softmax((q / 8.0) @ k.transpose(0, 2, 1))
            context = (probabilities @ v).transpose(1, 0, 2).reshape(len(ids), 768)
            h = norm(h + linear(context, att + "out_lin"), base + "sa_layer_norm")
            z = linear(h, base + "ffn.lin1")
            gelu = z * 0.5 * (1 + erf(z / math.sqrt(2)))
            h = norm(h + linear(gelu, base + "ffn.lin2"), base + "output_layer_norm")
        cls = np.maximum(linear(h[0], "pre_classifier"), 0)
        return float(softmax(linear(cls, "classifier"))[1])


def predict(text, suffix, folder):
    tag = BUNDLES[suffix]
    weights, terms, tokens = small_models(folder, tag)
    edited = without_links(text)
    rows = []
    for message in [text] + ([edited] if edited and edited != text else []):
        values = (logistic(message, weights, terms), bilstm(message, weights, tokens),
                  transformer(message, folder, tag))
        if not all(0 <= p <= 1 for p in values):
            raise ValueError("Invalid model output.")
        rows.append({"text": message, "models": {k: {"score": v} for k, v in zip(NAMES, values)}})
    return rows
