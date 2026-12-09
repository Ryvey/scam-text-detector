"""BiLSTM trained from scratch in PyTorch.

Run:  uv run python -m scam_detector.lstm

Each message becomes a list of word ids. An embedding layer turns each id
into a vector, a bidirectional LSTM reads the message both ways, and we keep
the strongest signal across all words (max pooling) before a final layer
gives one scam score.
"""

import re
from collections import Counter

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn

from scam_detector.evaluate import MODELS, evaluate, load

torch.manual_seed(42)
MAX_LEN = 60


def tokenize(text):
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+|\b[\w-]+\.(com|net|org|info|co|uk|io|top|us)\S*", " <url> ", text)
    text = re.sub(r"\d+", " <num> ", text)
    return re.findall(r"<url>|<num>|[a-z']+|[£$€!?]", text)


class Vocab:
    def __init__(self, texts, min_count=2):
        counts = Counter(w for t in texts for w in tokenize(t))
        self.itos = ["<pad>", "<unk>"] + [w for w, c in counts.items() if c >= min_count]
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    def encode(self, texts):
        ids = np.zeros((len(texts), MAX_LEN), dtype=np.int64)
        for row, t in enumerate(texts):
            toks = [self.stoi.get(w, 1) for w in tokenize(t)][:MAX_LEN]
            ids[row, : len(toks)] = toks
        return torch.from_numpy(ids)


class BiLSTM(nn.Module):
    def __init__(self, vocab_size, emb=100, hidden=64):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb, padding_idx=0)
        self.lstm = nn.LSTM(emb, hidden, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(0.3)
        self.out = nn.Linear(2 * hidden, 1)

    def forward(self, x):
        h, _ = self.lstm(self.emb(x))                 # (batch, words, 2*hidden)
        h = h.masked_fill((x == 0).unsqueeze(-1), -1e9)  # ignore padding
        return self.out(self.drop(h.max(dim=1).values)).squeeze(-1)


def predict_proba(model, vocab, texts):
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(vocab.encode(texts))).numpy()


def main(epochs=10, batch_size=32):
    train, val = load("train"), load("val")
    vocab = Vocab(train["text"])
    x, y = vocab.encode(train["text"].tolist()), torch.tensor(train["label"].values, dtype=torch.float32)

    model = BiLSTM(len(vocab.itos))
    pos_weight = (y == 0).sum() / (y == 1).sum()  # scams are only 13% of the data
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    best_f1, best_state = -1, None
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(x))
        for i in range(0, len(x), batch_size):
            idx = order[i : i + batch_size]
            opt.zero_grad()
            loss = loss_fn(model(x[idx]), y[idx])
            loss.backward()
            opt.step()
        val_f1 = f1_score(val["label"], predict_proba(model, vocab, val["text"].tolist()) > 0.5)
        print(f"epoch {epoch:2d}  loss {loss.item():.3f}  val F1 {val_f1:.3f}")
        if val_f1 > best_f1:  # keep the epoch that does best on validation (early stopping)
            best_f1, best_state = val_f1, {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    MODELS.mkdir(exist_ok=True)
    torch.save({"state": best_state, "itos": vocab.itos}, MODELS / "lstm.pt")
    evaluate(lambda texts: (predict_proba(model, vocab, texts) > 0.5).astype(int), "lstm")


if __name__ == "__main__":
    main()
