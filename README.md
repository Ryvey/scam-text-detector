# Scam Text Detector

APAN 5910 Applied Deep Learning & AI, final project (Fall 2026).

**Question:** can a model trained on older scam text messages still catch newer, AI-written ones?

## Data
| Set | Source | Use |
|---|---|---|
| Old (2011-12) | UCI SMS Spam Collection (Almeida et al., 2011) | train / validation / test |
| Real 2022-23 | SMS gateway phishing (Nahapetyan et al., IEEE S&P 2024), English, deduplicated | test only (scams only) |
| AI-written 2026 | `data/ai_written_2026.csv`, written with an LLM, checked by hand | test only |

`python -m scam_detector.data` downloads the raw files into `data/raw/` and builds `data/processed/`.

## How to run
```
uv sync
uv run python -m scam_detector.data       # download + clean data
uv run python -m scam_detector.baseline   # tf-idf + logistic regression
uv run python -m scam_detector.lstm       # BiLSTM (about 30 seconds on CPU)
uv run python -m scam_detector.bert       # DistilBERT (downloads ~250 MB, 10-20 min on CPU)
```
Results are saved in `results/`.

## Results so far (recall = share of scams caught)
| Model | Old scams | Real 2022-23 | AI-written 2026 | False alarms (2026) |
|---|---|---|---|---|
| tf-idf + logistic regression | 94.9% | 63.4% | 63.3% | 18.2% |
| BiLSTM | 90.8% | 67.8% | 55.0% | 12.7% |
| DistilBERT | to run | | | |

## Status
- [x] Project setup and proposal
- [x] Data pipeline
- [x] Baseline
- [x] BiLSTM
- [x] DistilBERT script
- [ ] DistilBERT results
- [ ] Retrain with newer scams added, compare
- [ ] Gradio demo
- [ ] Report
