# Scam Text Detector

APAN 5910 Applied Deep Learning & AI, final project (Fall 2026).

**Question:** can a model trained on older scam text messages still catch newer, AI-written ones?

## Data
- Training: SMS phishing dataset (Mishra & Soni, 2022), Mendeley Data.
- Test 1: real phishing texts collected in 2024 by Smishtank (Timko & Rahman, 2024).
- Test 2: current-style scams (toll fees, bank alerts, crypto offers) generated with an LLM and checked by hand.

Raw data goes in `data/raw/` and is not committed.

## Models
1. tf-idf + logistic regression (baseline)
2. BiLSTM (PyTorch)
3. Fine-tuned DistilBERT (PyTorch / Hugging Face)

Metrics: precision, recall and F1 on each test set.

## Setup
```
uv sync
```

## Status
- [x] Project setup and proposal
- [ ] Data download and cleaning
- [ ] Baseline
- [ ] BiLSTM
- [ ] DistilBERT
- [ ] Gradio demo
- [ ] Report
