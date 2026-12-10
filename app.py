"""Gradio demo: paste a text message, pick a model, see the scam score and which words drove it.

Run:  uv run python app.py     (then open the link it prints)
Train the models first (uv run python -m scam_detector.run_all).
"""

import gradio as gr
import joblib
import numpy as np
import torch

from scam_detector import lstm
from scam_detector.evaluate import MODELS

REGIME_NAMES = {"": "old data only", "_updated_synth": "updated (2022 scams + modern legit texts)"}


def load_models():
    """Find every trained model in models/ and wrap it as text -> scam probability."""
    found = {}
    for suffix, regime in REGIME_NAMES.items():
        path = MODELS / f"baseline{suffix}.joblib"
        if path.exists():
            m = joblib.load(path)
            found[f"tf-idf + logistic regression, {regime}"] = lambda t, m=m: m.predict_proba(t)[:, 1]
        path = MODELS / f"lstm{suffix}.pt"
        if path.exists():
            ckpt = torch.load(path)
            vocab = lstm.Vocab([])
            vocab.itos = ckpt["itos"]
            vocab.stoi = {w: i for i, w in enumerate(vocab.itos)}
            m = lstm.BiLSTM(len(vocab.itos))
            m.load_state_dict(ckpt["state"])
            found[f"BiLSTM, {regime}"] = lambda t, m=m, v=vocab: lstm.predict_proba(m, v, t)
        path = MODELS / f"bert{suffix}"
        if path.exists():
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            from scam_detector import bert
            tok = AutoTokenizer.from_pretrained(path)
            m = AutoModelForSequenceClassification.from_pretrained(path).to(bert.DEVICE)
            found[f"DistilBERT, {regime}"] = lambda t, m=m, tok=tok: bert.predict_proba(m, tok, t)
    return found


MODELS_LOADED = load_models()


def log_odds(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def explain(text, model_name):
    """Score the message, then remove one word at a time to see how much each word matters.

    We compare log-odds rather than probabilities, so words still show up when the
    model is already very sure (a probability stuck at 0.999 hides everything).
    """
    predict = MODELS_LOADED[model_name]
    words = text.split()
    full = float(predict([text])[0])
    without = predict([" ".join(words[:i] + words[i + 1:]) for i in range(len(words))])
    effect = log_odds(full) - log_odds(without)  # > 0: the word pushes toward scam
    effect = effect / max(np.abs(effect).max(), 1e-9)  # scale to -1..1 for coloring
    highlights = [(w + " ", round(float(e), 3)) for w, e in zip(words, effect)]
    verdict = "Likely SCAM" if full >= 0.5 else "Looks normal"
    return {verdict: full if full >= 0.5 else 1 - full}, highlights


EXAMPLES = [
    "E-ZPass Notice: You have an unpaid toll balance of $6.85. Pay by 12/11 to avoid a $50 late fee: ezpass-tollpay.info",
    "Your Uber code is 4291. Never share this code.",
    "Hi Mom, I dropped my phone, this is my new number. Can you text me on WhatsApp? I need help paying a bill today.",
    "Running 10 min late, grab us a table",
]

with gr.Blocks(title="Scam Text Detector") as demo:
    gr.Markdown("# Scam Text Detector\nPaste a text message. Red words push the score toward scam, "
                "purple words toward normal. Compare the old-data model with the updated one.")
    with gr.Row():
        with gr.Column():
            text = gr.Textbox(label="Text message", lines=4)
            choice = gr.Dropdown(list(MODELS_LOADED), value=next(iter(MODELS_LOADED), None), label="Model")
            button = gr.Button("Check message", variant="primary")
        with gr.Column():
            verdict = gr.Label(label="Prediction")
            words = gr.HighlightedText(label="Which words mattered", color_map=None,
                                       combine_adjacent=False, show_legend=True)
    gr.Examples(EXAMPLES, inputs=text)
    button.click(explain, [text, choice], [verdict, words])

if __name__ == "__main__":
    demo.launch()
