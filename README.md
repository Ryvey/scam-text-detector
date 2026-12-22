# ScamScope

**[Launch the ScamScope demo ↗](https://ryvey.github.io/scam-text-detector/)** · [Four-page report](docs/ScamScope_Report.pdf) · [Class discussion guide](docs/Discussion.md)

**Do SMS classifiers recognize a scam when the link disappears?**

Ryvey Rahman · Columbia University · APAN 5910 Applied Deep Learning & AI · Fall 2026

The updated DistilBERT flagged 65 of 66 synthetic scams containing web addresses. After deleting the addresses from those same messages, it flagged 16. All three updated classifiers missed the four family impersonation examples. A low model score cannot authenticate a sender.

The same model also flagged 35 of 40 normal texts that contain a link. The main test hid this, because only 2 of its 110 normal texts match the link rule. Adding 60 normal texts with links to the training data cut DistilBERT's false alarms on them from an average of 30.7 to 1.7 of 40.

![Six paired link-removal comparisons](figures/fig7_links.png)

## Open the demo

[Open the interactive dashboard](https://ryvey.github.io/scam-text-detector/) in your browser. No installation or account is required. Use **Clear** and type a fictional SMS. Select **Analyze message** to send it to the Python service on Render and get live logistic regression, BiLSTM and DistilBERT scores. Switch training setups and select Analyze again to compare them. A sleeping server can take about a minute to respond. Use fictional or redacted messages only.

The **Live inference** badge identifies new predictions. The six **Saved** examples show recorded predictions and word-level explanations. If the service is unavailable, the site reports that it could not make a prediction. [Backend and verification](serve/README.md) · [Model files](https://github.com/Ryvey/scam-text-detector/releases/tag/inference-v1) · [API status](https://scamscope-ryvey.onrender.com/api/status)

For offline use, download the repository, extract it and double-click `ScamScope.html`. The [editable report](docs/ScamScope_Report.md) is also available in the repository.

1. In **Analyzer**, start with Delivery. Select **Show scores without link** and compare the scores. Restore the link, then try Family and Appointment. **Normal text + link** shows a false alarm.
2. Switch between **Historical** and **Updated**. The six featured cases include word removal explanations. The label is the synthetic scenario's intended class.
3. In **Model results**, change the test source or training setup. Move the threshold to explore the synthetic confusion matrix. Select an error to open it at the analyzer's fixed 50% threshold.
4. **Data shift** compares sources, training options, validation histories and category counts. **Link lab** shows paired results, the test on normal texts with links and both training experiments. **Methods** explains scope and limitations.

The downloaded offline HTML includes recorded classifier scores by ID for all 219 synthetic examples, six featured messages and a simple web-address rule for custom text. The displayed text is redacted for the demo. Recorded scores refer to the original synthetic inputs. Training vocabulary, trained checkpoints and raw message bodies are excluded from the HTML. To score new messages without sending them to Render, run the local Python server with trusted checkpoints. Use fictional or redacted inputs.

## Run Python locally

Install [uv](https://docs.astral.sh/uv/). Use the repository root for all commands. Python 3.14 was used for the local study. The lock also supports earlier Python versions from 3.10. Dependency installation and first-time training require network access.

```sh
uv sync --locked
uv run python app.py --open
```

The server binds to 127.0.0.1 on port 7874. Pass `--port 7875` if occupied. On Windows, [Start-ScamScope.cmd](Start-ScamScope.cmd) uses an existing project environment or opens the standalone demo if no environment exists. Close the server with Ctrl+C. The first custom request loads available local checkpoints. The mode button explains which results are saved. Checkpoints and raw downloads are excluded from Git. Only use models you trained or trust.

### Train and regenerate

```sh
uv run python -m scam_detector.run_all
uv run python app.py --open
```

A full run downloads public data and the base transformer, fits the 12 training configurations, repeats BiLSTM training, runs all the link experiments, and rebuilds the results, figures and HTML. Allow several hours on a laptop CPU. This overwrites generated results, so use a separate checkout to preserve the submitted snapshot. The static report describes the submitted runs.

For a quicker **two-model live demo** with historical and updated training, run the following in a fresh checkout. These commands leave the standalone dashboard's saved results unchanged.

```sh
uv run python -m scam_detector.data
uv run python -m scam_detector.baseline
uv run python -m scam_detector.baseline --updated --synthetic
uv run python -m scam_detector.lstm
uv run python -m scam_detector.lstm --updated --synthetic
uv run python app.py --open
```

Add `uv run python -m scam_detector.bert` and `uv run python -m scam_detector.bert --updated --synthetic` for live transformer inference. In partial runs, do not mix newly trained outputs with old predictions in a published comparison.

## Findings

Single checkpoints trained on UCI plus both additions. The transparent link rule requires no training. Gateway data only support recall. All other columns below use the synthetic set and a 0.50 cutoff where relevant.

| Classifier | Gateway recall | Synthetic recall | False alarms | Precision | F1 | ROC AUC |
|---|---:|---:|---:|---:|---:|---:|
| URL or domain rule | 100.0% | 60.6% | 1.8% | 97.1% | .746 | .794 |
| TF-IDF logistic regression | 94.7% | 79.8% | 20.9% | 79.1% | .795 | .839 |
| BiLSTM | 98.8% | 78.0% | 13.6% | 85.0% | .813 | .869 |
| DistilBERT | 98.1% | 71.6% | 0.9% | 98.7% | .830 | .913 |

The lower false-alarm rate comes with missed scams. Updated DistilBERT missed 31 of 109 synthetic scams and flagged one of 110 legitimate messages. Its old-data counterpart missed 14 and flagged 60 legitimate messages. See [aligned scores](results/aligned.json), [intervals and original seed study](results/summary.md), and [paired results](results/link_effect.json). The link rule has binary output, so its AUC represents a single decision point with linear interpolation.

**Training intervention.** For each of five matched seeds, one new BiLSTM trained with intact 2022 messages and one with the web addresses removed from 556 of those 1,113 messages. Edited recall improved in all five pairs. False alarms rose in all five pairs too. The mean full-set F1 moved from .835 to .834. These runs use a newly deterministic gateway split and differ from the original seed study. [Per-seed results](results/robustness.json)

![Paired changes across five seeds](figures/fig8_trials.png)

**Normal texts with links.** Every one of the 1,113 added scams has a web address, but only 2 of the 120 added normal texts match the link rule. To test the effect, 40 new normal texts that all contain a link were scored with the saved updated models. [Scores for each text](results/linked_legit.csv)

| Updated classifier | Normal texts flagged | Same texts, link removed |
|---|---:|---:|
| TF-IDF logistic regression | 21 / 40 | 6 / 40 |
| BiLSTM | 34 / 40 | 4 / 40 |
| DistilBERT | 35 / 40 | 1 / 40 |

Each model was then trained again with and without 60 other normal texts that contain links. The table shows averages before → after. [Every run](results/linked_legit_retrain.json)

| Classifier | Normal texts flagged / 40 | Linked scams caught / 66 | Scams caught after link removal / 66 | Main test F1 |
|---|---:|---:|---:|---:|
| TF-IDF logistic regression (1 fit) | 21 → 13 | 66 → 66 | 60 → 60 | .795 → .813 |
| BiLSTM (5 seeds) | 28.6 → 8.6 | 65.2 → 64.2 | 32 → 40.4 | .830 → .835 |
| DistilBERT (3 seeds) | 30.7 → 1.7 | 65.7 → 65 | 32.7 → 24 | .855 → .865 |

The extra texts fix most of the false alarms. They do not reliably help the models catch scams whose links were removed, and results on those vary a lot between DistilBERT seeds.

![Before and after adding normal texts with links](figures/fig9_linked_normal.png)

The same LLM wrote the 40 test texts and the 60 training texts, so real messages may be harder. The DistilBERT retraining used bfloat16 on a CPU. The live app still serves the original updated models.

## Data and interpretation

| Source | Role |
|---|---|
| [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) via [TSV mirror](https://github.com/justmarkham/pycon-2016-tutorial/blob/master/data/sms.tsv) | 5,169 unique historical texts. Stratified train, validation and test sets of 3,618, 775 and 776. Spam is a proxy for scam risk. |
| [Nahapetyan et al., IEEE S&P 2024](https://github.com/wspr-ncsu/sms-phishing) | 1,113 gateway positives from 2022 for optional training. 425 per 2023 snapshot. 417 exact shared messages for the submitted comparison. |
| [Synthetic legitimate messages](data/synthetic_legit_train.csv) | 120 LLM-written training examples, no exact overlap with synthetic test texts. |
| [Normal texts with links](data/linked_legit_test.csv) | 40 LLM-written test texts and [60 training texts](data/linked_legit_train.csv). They share no messages or web addresses. |
| [Synthetic stress test](data/ai_written_2026.csv) | 109 simulated scams and 110 legitimate texts in contemporary styles. These are constructed scenarios, not observations of real 2026 traffic. |

The original gateway snapshots differ in eight texts per set. The raw per-run JSON and CSV files preserve the original 425-row results for audit. For cross-model numbers use [aligned.json](results/aligned.json), which matches exact text, checks labels and records a SHA-256 digest. Clean rebuilds now break timestamp ties deterministically and normally compare all 425 rows. Source files are checked by SHA-256. Scores can change after rebuilding, across package versions, and with hardware or random seed.

The English filter is a heuristic and the 40-letter fingerprint does not remove every template variant. Changing data source, class composition, period and label definition together cannot isolate temporal drift. Message-level bootstrap intervals do not include model retraining or template dependence. Neither the test class ratio nor the simulated message style establishes production performance. Generator details and original prompts were not recorded consistently. The CSVs are the reproducible inputs.

### Historical split check

[Audit results](results/split_audit.json) show zero exact training matches in either historical holdout. Trimming outer whitespace and lowercasing exposes six validation matches (five spam and one legitimate) and three test matches (all spam). Excluding those three from the saved predictions shifts historical recall from 93/98 to 90/95 for logistic regression, 91/98 to 88/95 for BiLSTM and 96/98 to 93/95 for DistilBERT. This checks sensitivity to the test rows alone. The original validation choices remain in effect.

To reproduce the check from a fresh checkout, prepare the input splits and run the audit. This uses the committed historical predictions, checks row and label alignment, and prints aggregates without modifying the study. The first command downloads the public source snapshots.

```sh
uv run python -m scam_detector.data
uv run python -m scam_detector.split_audit
```

## Verify and review

```sh
uv run python -m unittest discover -s tests -v
node tests/portable.cjs
```

Node is optional and only needed for the browser-code unit tests. The Python suite uses the committed artifacts and requires no model downloads. The optional test checks the five views, paired display, missing alerts and offline rule. The tests are intended for a coherent snapshot or completed full run.

| Module in src/scam_detector | Purpose |
|---|---|
| data, evaluate | Snapshots, preprocessing, splits and metrics |
| baseline, lstm, bert, seeds | Logistic regression, PyTorch training, fine-tuning and repeat runs |
| links, ablation, robustness | Domain matching, paired deletions, bootstrap intervals and matched training |
| linked_legit | Test on normal texts with links, and retraining with more of them |
| inference, study, analysis, study_plots | Local scoring, exact alignment, summaries and figures |
| dashboard, run_all | Assemble the self-contained web app and orchestrate training |

[Development and discussion notes](docs/Discussion.md) · [Original proposal](PROPOSAL.md) · [Original interface](figures/fig6_demo.png)

Claude assisted with the first implementation. Codex assisted with the audit, experiments, application, tests and report preparation. Git records the iterations. No service receives messages from the local scoring code.
