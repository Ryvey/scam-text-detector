# ScamScope class discussion guide

[Open the app](https://ryvey.github.io/scam-text-detector/) · [Read the four-page report](ScamScope_Report.pdf) · [Browse the submitted code](https://github.com/Ryvey/scam-text-detector)

## The finding in 30 seconds

A rule that flags links caught all 417 phishing messages in one dataset. That impressive number hid a problem. Every message was a positive with a web address. On a second test, updated DistilBERT caught 65 of 66 linked scams, then only 16 when the addresses were removed. Training a BiLSTM with fewer links improved its recall on edited scams, but it also doubled the rate of false alarms. The reverse test was worse. Updated DistilBERT flagged 35 of 40 normal texts just because they had links. Adding 60 normal texts with links to training cut that to about 2. Which mistake would matter more to someone who depends on these warnings?

## A two-minute demo

1. In **Analyzer**, choose **Updated** and **Delivery**. Ask the room to predict what will happen when the link disappears. Select **Show scores without link**. DistilBERT drops from 99.7% to 4.4%. This is a saved example. The percentages are model scores. They have not been calibrated to estimate the probability of fraud.
2. Choose **Family**. All three models miss the simulated request for help from a new number. The words alone cannot establish the identity of the sender.
3. Choose **Normal text + link**. All three models flag an ordinary delivery update. Select **Show scores without link** and the DistilBERT score drops. This is the false alarm that the first test missed.
4. Choose **Clear**. Paste the fictional message below, select **Analyze message** and wait for **Live inference**. New text goes to the Python server. Avoid real messages and personal details. The page wakes the server when it opens, which can take over a minute, so open it a few minutes early.
5. Compare the linked and edited scores. Switch to **Historical** and analyze again. The message is a benign invitation. The two high updated neural scores are false alarms. This example is separate from the 219 test texts.
6. In **Link lab**, show the table of normal texts with links and what changed after retraining. Then point to the five paired training runs. Each pair uses the same random seed. Both edited recall and false alarms increased in all five pairs. Ask whether to accept roughly seven extra false alerts per 110 legitimate texts for better detection on the edited examples.

> Can we move our study session to Thursday at the library? Details at example.org/notes

| Study invitation | Logistic regression | BiLSTM | DistilBERT |
|---|---:|---:|---:|
| Updated, linked | 32.3% | 93.6% | 99.1% |
| Updated, link removed | 29.6% | under 0.1% | 1.1% |
| Historical, linked | 13.4% | 0.3% | 18.9% |
| Historical, link removed | 13.4% | under 0.1% | 0.3% |

If the server is unavailable, the six saved cases, figures and results are still available. The public repository's standalone HTML uses a link rule for custom text when opened offline. Use the website for live three-model scoring.

## Trace one prediction through the code

| Open | Find | Explain it in your own words |
|---|---|---|
| [data.py](../src/scam_detector/data.py) | `load_old`, `signature`, `main` | Historical spam labels differ from gateway phishing labels. Exact deduplication and the gateway fingerprint address different forms of repetition. |
| [evaluate.py](../src/scam_detector/evaluate.py) | `build_training`, `score` | Three learned models times four training sets give 12 configurations. Updated in the analyzer includes both the 1,113 gateway positives and 120 synthetic legitimate texts. |
| [baseline.py](../src/scam_detector/baseline.py) | `build_model` | Logistic regression weights individual words and adjacent word pairs. This baseline tests how far surface features can go. |
| [lstm_tokens.py](../src/scam_detector/lstm_tokens.py) and [lstm.py](../src/scam_detector/lstm.py) | `tokenize`, `Vocab.encode`, `BiLSTM.forward` | Some addresses become a shared URL token. Sixty word IDs become 60 vectors of length 100. Forward and backward states give 128 features per position. Masking excludes padding from max pooling. A linear layer and sigmoid give a score. |
| [bert.py](../src/scam_detector/bert.py) | `train_model`, `predict_proba` | Start with pretrained DistilBERT, tokenize up to 64 subword positions and fine-tune with weighted cross-entropy. Softmax yields two scores. Read the positive class. |
| [study.py](../src/scam_detector/study.py) and [split_audit.py](../src/scam_detector/split_audit.py) | `aligned`, `overlap` | Match exact test texts and labels across runs. Separately check whether case and outer whitespace hide historical training matches. |
| [ablation.py](../src/scam_detector/ablation.py) and [robustness.py](../src/scam_detector/robustness.py) | `paired_summary`, `mask_training_links` | First, keep the weights fixed and edit test inputs. Then train ten new models, changing the availability of the cue in training. |
| [linked_legit.py](../src/scam_detector/linked_legit.py) | `score_saved`, `retrain` | Score 40 normal texts with and without their links. Then train each model twice per seed, changing only whether 60 other normal texts with links are included. |
| [api.py](../serve/api.py), [runtime.py](../serve/runtime.py) and [verify.py](../serve/verify.py) | `analyze`, `predict`, `check` | The hosted page sends a submitted message to FastAPI. The CPU server uses the exported weights. The verification script checks original and edited scores against saved results. |

## Practice questions

**Why did the transformer earn the highest F1 while catching fewer scams?** Of 109 synthetic scams it caught 78 and missed 31. Of 110 legitimate texts it flagged one and left 109 alone. Precision is 78/79 or 98.7%, recall is 78/109 or 71.6%, and F1 is 156/188 or .830. Logistic regression caught 87 but raised 23 false alarms. At another threshold the tradeoff could change. [Aligned results](../results/aligned.json)

**Why did DistilBERT look so good at first?** It raised one false alarm on 110 normal texts, but only 2 of those texts match the link rule. In training, all 1,113 added scams have a web address and only 2 of the 120 added normal texts match the rule. The model learned that a link means a scam, and the test rarely contradicted it. On 40 normal texts with links it was wrong 35 times. [Scores](../results/linked_legit.csv)

**Did retraining fix it?** False alarms on the 40 linked texts fell for every model. DistilBERT went from an average of 30.7 to 1.7, the BiLSTM from 28.6 to 8.6 and logistic regression from 21 to 13. They still caught almost all of the 66 linked scams, averaging 65, 64.2 and 66. It did not fix the other mistake. After link removal, DistilBERT caught 32.7 scams on average before the change and 24 after. The same LLM wrote the training and test texts, so this shows the fix works on similar texts. It does not show how the models behave in a real inbox. [Runs](../results/linked_legit_retrain.json)

**Why does Table 1 show 15 false alerts for the BiLSTM when repeat runs show fewer?** Table 1 uses one saved model. Five repeat runs averaged 6.4 false alerts out of 110. Small neural models change from seed to seed, so averages are safer than one run.

**Why use a paired comparison?** Each original message is its own control. At the 0.50 threshold, 49 flags were lost and none gained. The difference is 49/66 or 74.2 percentage points. Resampling whole pairs 10,000 times gives an interval for the decline of 63.6 to 84.8 points. The interval excludes training randomness. Deletion may change grammar or the requested action. [Paired results](../results/link_effect.json)

**Why only 417 messages?** Each saved 2023 snapshot contained 425 rows. Eight texts in each were different. Comparing the common 417 avoids rewarding a model for receiving easier examples. New builds break timestamp ties deterministically. On this positive-only sample precision in normal use and false alarm rate cannot be estimated.

**Did training overlap with evaluation?** There were no exact historical training matches. Trimming outer spaces and lowercasing revealed six validation and three test matches. Removing the three positive test rows changed historical logistic recall from 93/98 to 90/95. The saved scores stayed fixed. A stronger follow-up would group normalized texts and related templates before splitting, then retrain and reselect checkpoints. [Audit](../results/split_audit.json)

**Why do the two BiLSTM results have different starting values?** Table 1 uses a single saved checkpoint. The link training experiment compares five new matched seeds with a revised deterministic split. Edited recall increased from 52.1% to 84.8%, while false alarms rose from 5.8% to 12.0%. Original-set mean F1 went from .835 to .834. This follow-up was inspired by the test results and needs independent confirmation. [Ten training runs](../results/robustness.json)

**What does 1,710 mean?** The export check compares 219 originals plus 66 edits across three models and two setups. The largest absolute difference was about 0.00000218, with zero changed decisions at 0.50. This establishes agreement between implementations. The same wrong answer can appear in both. [Verification details](../serve/README.md)

**What did each agent contribute?** Claude helped build the initial training pipeline and interface. Codex helped check alignment, test link removal, repeat training, revise the interface, deploy the backend and draft the report. Claude then reviewed that work, found the gap in the test data, wrote the 40 and 60 linked texts and ran the last retraining. Describe your own decisions, one weakness you noticed and a result you personally checked. For example, explain why seeing Python files on GitHub led you to ask for a live website.

## A five-minute rehearsal

- Read the two personal sections in the report. Make sure they express your experience. Explain your motivation without reading the page aloud.
- Predict the result for the fictional invitation before pressing Analyze. Try changing one detail and explain why a single example cannot estimate accuracy.
- Compute 49/66 from [the saved link counts](../results/link_effect.json). Locate the line in `paired_summary` that resamples pairs.
- Explain the difference between removing a link before prediction and training a model with fewer links. Identify one reason the second experiment needs fresh data.
- Close the notes and give the 30-second explanation in your own words.
