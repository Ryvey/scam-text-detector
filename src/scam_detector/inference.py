"""Local, lazy inference shared by the dashboard and the paired evaluation."""
from functools import lru_cache
from pathlib import Path
import re
import math

from .links import without_links

MODELS = Path(__file__).resolve().parents[2] / "models"
NAMES = ("baseline", "lstm", "bert")
VARIANTS = ("", "_updated_synth")
EXT = {"baseline": ".joblib", "lstm": ".pt", "bert": ""}


def available(suffix):
    return [name for name in NAMES if (MODELS / (name + suffix + EXT[name])).exists()]


@lru_cache(maxsize=6)
def predictor(name, suffix):
    """Only open checkpoints produced locally by this project."""
    if name not in NAMES or suffix not in VARIANTS:
        raise ValueError("Unknown model or training setup")
    path = MODELS / (name + suffix + EXT[name])
    if name == "baseline":
        import joblib
        pipe = joblib.load(path)
        return lambda texts: pipe.predict_proba(texts)[:, 1]

    import torch
    torch.set_num_threads(min(3, torch.get_num_threads()))
    if name == "lstm":
        from . import lstm
        ckpt = torch.load(path, weights_only=True, map_location="cpu")
        vocab = lstm.Vocab([])
        vocab.itos = ckpt["itos"]
        vocab.stoi = {word: i for i, word in enumerate(vocab.itos)}
        net = lstm.BiLSTM(len(vocab.itos))
        net.load_state_dict(ckpt["state"])
        return lambda texts: lstm.predict_proba(net, vocab, texts)

    from . import bert
    tok = bert.AutoTokenizer.from_pretrained(path, local_files_only=True)
    net = bert.AutoModelForSequenceClassification.from_pretrained(
        path, local_files_only=True).to(bert.DEVICE)
    return lambda texts: bert.predict_proba(net, tok, texts)


def variants(text):
    """Keep whitespace outside the deleted word unchanged."""
    return [text] + [text[:m.start()] + text[m.end():] for m in re.finditer(r"\S+", text)]


def logit(p):
    p = min(1 - 1e-6, max(1e-6, float(p)))
    return math.log(p / (1 - p))


def explain_batch(predict, texts):
    groups = [variants(t) for t in texts]
    scores = iter(predict([t for group in groups for t in group]))
    results = []
    for group in groups:
        score = float(next(scores))
        shifts = [round(logit(score) - logit(next(scores)), 3) for _ in group[1:]]
        results.append({"score": score, "effects": shifts})
    return results


def analyze(text, suffix):
    text = text.strip()
    if not text or len(text) > 600 or len(text.split()) > 80:
        raise ValueError("Enter a message of 1–600 characters and up to 80 words.")
    if suffix not in VARIANTS:
        raise ValueError("Unknown training setup")
    stripped = without_links(text)
    texts = [text] + ([stripped] if stripped and stripped != text else [])
    rows = [{"text": t, "models": {}} for t in texts]
    for name in available(suffix):
        for row, result in zip(rows, explain_batch(predictor(name, suffix), texts)):
            row["models"][name] = result
    if not rows[0]["models"]:
        raise ValueError("No local checkpoints. Select a saved example or train a model.")
    return rows
