# Do Scam Detectors Go Out of Date?

APAN 5910 Applied Deep Learning & AI, final project (Fall 2026), Ryvey Rahman.

**Question:** can a model trained on older scam text messages still catch newer ones, and what is the cheapest way to fix it when it can't?

**Short answer:** no. Trained on 2012 messages, the baseline and BiLSTM catch only ~60-67% of 2023 and 2026-style scams, and DistilBERT keeps its recall only by flagging 55% of modern legitimate texts. Retraining with recent scams fixes recall but flags 36-53% of modern legitimate texts (bank alerts, delivery updates, login codes), because "normal" texts drifted too. Adding recent scams **and** 120 LLM-written modern legitimate texts gives every model its best F1: the BiLSTM catches 99% of 2023 scams and 76% of 2026-style scams with 7% false alarms (mean of 5 seeds), and DistilBERT 98% and 72% with under 1% false alarms. Conversational scams ("Hi Mom, this is my new number") are missed by every model.

| Model, trained on old data + both additions | 2023 scams caught | 2026 scams caught | 2026 normal texts flagged | 2026 F1 | 2026 ROC-AUC |
|---|---|---|---|---|---|
| tf-idf + logistic regression | 94.8% | 79.8% | 20.9% | 0.795 | 0.84 |
| BiLSTM (5 seeds) | 99.3% | 76.1% | 7.1% | 0.831 | 0.85 |
| DistilBERT | 98.1% | 71.6% | 0.9% | 0.830 | 0.91 |

Full tables with intervals: `results/summary.md`.

![Recall by test period](figures/fig1_drift.png)
![Effect of training data](figures/fig2_regimes.png)

## Data
| Set | Period | Messages | Use |
|---|---|---|---|
| [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) (deduplicated) | 2011-12 | 5,169 (13% spam), split 70/15/15 | train / validation / test |
| [SMS gateway phishing](https://github.com/wspr-ncsu/sms-phishing) (Nahapetyan et al., IEEE S&P 2024), English, near-duplicates removed | 2022 | 1,113 scams | optional extra training |
| same source | 2023 | 425 scams | test only |
| `data/ai_written_2026.csv`, written with an LLM, checked by hand | 2026 style | 109 scams + 110 normal, by type | test only |
| `data/synthetic_legit_train.csv`, written with an LLM | 2026 style | 120 normal texts | optional extra training |

`scam_detector.data` downloads the two public datasets into `data/raw/` and builds `data/processed/`.

## Models and training setups
- tf-idf + logistic regression (baseline)
- BiLSTM trained from scratch (PyTorch)
- DistilBERT fine-tuned with a plain PyTorch loop

Each is trained four ways: old data only, `--synthetic` (+ modern legit texts), `--updated` (+ 2022 scams), and both.

## How to run
```
uv sync
uv run python -m scam_detector.run_all              # everything (DistilBERT takes 45-90 min on a laptop CPU)
uv run python -m scam_detector.run_all --skip-bert  # everything except DistilBERT (~15 min)
uv run python app.py                                # Gradio demo
```
Single steps: `uv run python -m scam_detector.<data|baseline|lstm|bert|seeds|analysis> [--updated] [--synthetic]`.

Outputs: `results/summary.md` (all numbers with 95% bootstrap intervals and the 5-seed BiLSTM study), `results/errors.md` (most confident mistakes), `results/top_words.md`, `figures/`.

## Code
| File | What it does |
|---|---|
| `src/scam_detector/data.py` | download, clean, deduplicate, split by date |
| `src/scam_detector/evaluate.py` | training setups, metrics, saving predictions |
| `src/scam_detector/baseline.py` | tf-idf + logistic regression |
| `src/scam_detector/lstm.py` | BiLSTM |
| `src/scam_detector/bert.py` | DistilBERT fine-tuning |
| `src/scam_detector/seeds.py` | BiLSTM with 5 seeds per setup |
| `src/scam_detector/analysis.py` | tables, figures, error analysis |
| `src/scam_detector/run_all.py` | runs everything in order |
| `app.py` | Gradio demo with word-level explanations |

Built with Claude (Anthropic) as a coding agent; commits it made are marked co-authored.
