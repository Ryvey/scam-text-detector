"""Fine-tune DistilBERT, a small pretrained Transformer, with a plain PyTorch loop.

Run:  uv run python -m scam_detector.bert             (old data only)
      uv run python -m scam_detector.bert --updated   (old data + 2022 scams)

The first run downloads the pretrained model from Hugging Face (~250 MB).
On a laptop CPU, training takes roughly 10-20 minutes; a GPU is used if available.
"""

import json

import numpy as np
import torch
from sklearn.metrics import f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from scam_detector.evaluate import MODELS, RESULTS, evaluate, load, training_data

MODEL_NAME = "distilbert-base-uncased"
MAX_LEN = 64
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def predict_proba(model, tokenizer, texts, batch_size=64):
    model.eval()
    probs = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            enc = tokenizer(texts[i : i + batch_size], truncation=True, max_length=MAX_LEN,
                            padding=True, return_tensors="pt").to(DEVICE)
            probs.append(torch.softmax(model(**enc).logits, dim=-1)[:, 1].cpu())
    return torch.cat(probs).numpy()


def train_model(train, val, seed=42, epochs=3, batch_size=16, lr=2e-5, mixed=False):
    """Fine-tune on one training set and keep the epoch with the best validation F1.

    mixed=True runs the forward pass in bfloat16, about twice as fast on a CPU.
    """
    torch.manual_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2).to(DEVICE)

    texts, labels = train["text"].tolist(), torch.tensor(train["label"].values)
    # Scams are only 13% of training messages, so mistakes on them count more.
    weights = torch.tensor([1.0, (labels == 0).sum().item() / (labels == 1).sum().item()]).to(DEVICE)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)

    best_f1, best_state, history = -1, None, []
    for epoch in range(1, epochs + 1):
        model.train()
        order, losses = torch.randperm(len(texts)), []
        for step, i in enumerate(range(0, len(texts), batch_size)):
            idx = order[i : i + batch_size]
            enc = tokenizer([texts[j] for j in idx], truncation=True, max_length=MAX_LEN,
                            padding=True, return_tensors="pt").to(DEVICE)
            opt.zero_grad()
            with torch.autocast(DEVICE, dtype=torch.bfloat16, enabled=mixed):
                logits = model(**enc).logits
            loss = loss_fn(logits.float(), labels[idx].to(DEVICE))
            loss.backward()
            opt.step()
            losses.append(loss.item())
            if step % 50 == 0:
                print(f"epoch {epoch} step {step:4d}  loss {loss.item():.3f}")
        val_f1 = f1_score(val["label"], predict_proba(model, tokenizer, val["text"].tolist()) > 0.5)
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_f1": float(val_f1)})
        print(f"epoch {epoch}  val F1 {val_f1:.3f}")
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    return model, tokenizer, history


def main():
    train, suffix = training_data()
    model, tokenizer, history = train_model(train, load("val"))
    MODELS.mkdir(exist_ok=True)
    model.save_pretrained(MODELS / f"bert{suffix}")
    tokenizer.save_pretrained(MODELS / f"bert{suffix}")
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"bert{suffix}_history.json").write_text(json.dumps(history, indent=2))
    evaluate(lambda t: predict_proba(model, tokenizer, t), f"bert{suffix}")


if __name__ == "__main__":
    main()
