# How much does a scam detector rely on links?

Ryvey Rahman · Columbia University · APAN 5910 Applied Deep Learning & AI · Fall 2026

[Open ScamScope](https://ryvey.github.io/scam-text-detector/) · [GitHub repository](https://github.com/Ryvey/scam-text-detector) · [Trained model files](https://github.com/Ryvey/scam-text-detector/releases/tag/inference-v1)

## Why I chose this problem

I have been scammed a few times by bots online. I thought it would be a good idea if my app could be built into some devices or downloaded so that people could be made aware of scams, especially older adults.

One simulated message begins with “Hi Mom.” Someone using a new number asks for help paying a bill. All three updated models let it through. To a recipient deciding whether to send money, a low score could be dangerously reassuring. What cues do these classifiers actually use to raise a warning?

> Updated DistilBERT caught 65 of 66 simulated scams with links, but only 16 once the links were removed. It also flagged 35 of 40 normal texts that had links.

## What earlier work helps explain

Salman, Ikram and Kaafar [1] found URLs in 13% of the spam they studied from 2012 to 2017 and 37% from 2018 to 2023. In my 2023 comparison, all 417 messages contained a web address. That gap raises a sampling question. Their study covered broader spam, while my sample contains only phishing messages from public gateways. Treating 100% as the next point in their trend would confuse a change in the sample with a change over time.

Nahapetyan and colleagues [2] grouped 67,991 phishing messages into 35,128 campaigns using content similarity. My simpler filter can leave related templates in the sample. A model that recognizes one recurring message pattern could therefore earn credit many times. Repeated templates could also make the uncertainty interval on page 3 too narrow.

Geirhos and colleagues [3] describe how a model can learn an easy cue that fails when conditions change. Inspired by the behavioral tests in CheckList [4], I asked three questions. Would the same classifier still flag a message if its link disappeared? Would it flag a normal text just because it had a link? Could changing the training examples reduce that dependence?

## How to try the live models

In [ScamScope](https://ryvey.github.io/scam-text-detector/), choose Clear, enter a fictional text and select Analyze message. New texts go to FastAPI on Render, which runs the three models from Table 1. In 1,710 [comparisons with saved scores](https://github.com/Ryvey/scam-text-detector/blob/main/serve/README.md), every decision agreed. Scores cannot verify a sender.

---

# Data, training and evaluation

## Three sources with different roles

**Historical SMS.** After removing exact duplicate texts from the UCI collection [5], a stratified split with seed 42 allocated 3,618 messages to training, 775 to validation and 776 to testing. The positive class includes advertising, so spam is an imperfect proxy for fraud.

**Gateway phishing.** A heuristic selected likely English messages. To reduce repetition, the pipeline grouped messages by the first 40 letters left after processing links and numbers. The 2022 pool supplied 1,113 training examples. Two saved 2023 snapshots had 425 examples each, with eight unique to each. I compared the 417 shared texts after checking labels.

**Synthetic messages.** An LLM generated 109 scams and 110 normal test messages, plus 120 normal training messages with no exact test matches. The “2026” label describes a writing style. The original prompts were incompletely recorded, so the saved files define the experiment. This sample cannot establish real inbox prevalence.

## What the models learned

I compared a web-address rule with TF-IDF logistic regression on words and word pairs, a PyTorch BiLSTM trained from scratch and a fine-tuned DistilBERT [6]. The BiLSTM learns 100-dimensional word embeddings, reads in both directions with 64 hidden units each and max-pools over words. Both neural models used class-weighted losses. Historical validation F1 selected the best of ten BiLSTM epochs or three transformer epochs. I trained each model on historical texts alone, with either addition, or with both. The table uses both.

| Classifier | Caught / 109 | False alerts / 110 | Precision | F1 | ROC AUC |
|---|---:|---:|---:|---:|---:|
| Link rule | 66 | 2 | 97.1% | .746 | .794 |
| Logistic regression | 87 | 23 | 79.1% | .795 | .839 |
| BiLSTM | 85 | 15 | 85.0% | .813 | .869 |
| DistilBERT | 78 | 1 | 98.7% | .830 | .913 |

*Table 1. Synthetic test results for single checkpoints at a 0.50 cutoff. The BiLSTM row looks like an unlucky run. Five repeat runs of the same setup averaged 6.4 false alerts, not 15.*

## A benchmark that rewards a simple rule

Historical logistic regression caught 62.1% of the shared gateway scams. With both training additions, recall reached 94.7% for logistic regression, 98.8% for BiLSTM and 98.1% for DistilBERT. A rule that flagged every web address caught all 417. With no normal texts in this set, even a model that always sounded the alarm would score perfectly.

The synthetic test exposed the cost of false alarms. Historical DistilBERT caught 95 scams and flagged 60 normal messages. Adding both sources reduced false alarms to one, but scam detections fell to 78.

## Checking for overlap

No historical test text exactly matched training. Ignoring case and outer spaces exposed three matches, all spam. Excluding them changed historical logistic recall from 94.9% to 94.7%. The same [audit](https://github.com/Ryvey/scam-text-detector/blob/main/results/split_audit.json) found six matches in validation, which could still affect checkpoint selection.

---

# What changes when a link disappears?

## Removing links from scams

I took all 66 synthetic scams with a web address, deleted the address and scored the edited texts with the same weights. Updated DistilBERT lost 49 detections and gained none. Recall fell by **74.2 percentage points**, with a 95% paired bootstrap interval of 63.6 to 84.8 points. Three fresh training runs of the same setup caught 39, 37 and 22 edited scams, so the drop always appears but its size varies. On the other 43 synthetic scams, written without links from the start, the saved model caught only 13.

![Detections on the same 66 scams with and without links](../figures/fig7_links.png)

*Figure 1. Each row uses one checkpoint. The interval resamples 66 message pairs 10,000 times. It excludes variation from retraining and assumes independent pairs, which similar templates could violate.*

## Training with fewer links

Can training reduce that dependence? For each of five seeds, I trained one BiLSTM on intact texts and one with links deleted from 556 of the 2022 scams. Recall on the edited scams rose from 52.1% to 84.8%. False alarms on the 110 normal texts also rose, from 5.8% to 12.0%, and F1 stayed flat (.835 and .834). The model traded one mistake for another.

## Testing normal texts that have links

Table 1 makes DistilBERT look almost free of false alarms. That is misleading, because only 2 of its 110 normal texts match the link rule. I tested 40 new normal texts, such as delivery updates, receipts and shared photos, that all contain a link.

| Updated classifier | Normal texts flagged / 40 | Same texts, link removed |
|---|---:|---:|
| Logistic regression | 21 | 6 |
| BiLSTM | 34 | 4 |
| DistilBERT | 35 | 1 |

*Table 2. False alarms on normal texts with links. An LLM wrote these texts, so the rates may differ on real messages.*

The training data explains why. Every one of the 1,113 added scams has a web address, but only 2 of the 120 added normal texts match the link rule. Flagging links was an easy way for the models to fit those examples. Deleting a link can also change the grammar of a message, so these tests measure sensitivity to links. They cannot prove that the models use links alone.

---

# Teaching the model that links can be normal

I added 60 other normal texts with links and retrained every model on both versions of the data. False alarms on the 40 linked texts fell for every model. DistilBERT went from an average of 30.7 to 1.7, the BiLSTM from 28.6 to 8.6 and logistic regression from 21 to 13. They still caught almost all of the 66 linked scams, averaging 65, 64.2 and 66.

![False alarms and scams caught before and after adding normal texts with links](../figures/fig9_linked_normal.png)

*Figure 2. Averages over five BiLSTM seeds, three DistilBERT seeds and one logistic regression fit. Scams are the 66 with links. The 40 test texts and 60 training texts share no messages or web addresses.*

The fix solved only half the problem. When the links were deleted from scams, DistilBERT caught an average of 32.7 of 66 before this change and 24 after, with large swings between seeds. It learned to stop punishing normal links, not to spot scams without them.

The earlier test results inspired both training experiments, and the same LLM wrote the new training and test texts. A stronger follow-up would use real, consented messages with and without links in both classes.

## Working with coding agents

Claude was fairly simple to use, but I thought the app looked underwhelming. It helped me build the training pipeline and a Gradio demo that highlighted influential words. I had to select one model at a time, which made it hard to spot disagreements.

I first asked Codex to improve how the app looked. When I clicked my GitHub link, I saw Python code. Even after we published the website, it could only check new texts for links. Someone worried about a text they just received needs to check that particular message. I asked for live predictions. Now the app shows all three scores side by side. Codex also audited the results, ran the link removal experiments and helped draft this report.

I then asked Claude to review what Codex had made. It pointed out that almost none of our normal test texts had links, so one false alarm in 110 hid a real weakness. It wrote the 40 test texts, ran the retraining and revised this report. All the code tests had passed. The gap was in the test data, not the code.

## References and data

[1] [Salman, M., Ikram, M. & Kaafar, M. A. (2024). Investigating Evasive Techniques in SMS Spam Filtering. IEEE Access.](https://doi.org/10.1109/ACCESS.2024.3364671)

[2] [Nahapetyan, A. et al. (2024). On SMS Phishing Tactics and Infrastructure. IEEE S&P.](https://robocall.science/publication/sp24/) [Gateway data](https://github.com/wspr-ncsu/sms-phishing)

[3] [Geirhos, R. et al. (2020). Shortcut Learning in Deep Neural Networks. Nature Machine Intelligence.](https://doi.org/10.1038/s42256-020-00257-z)

[4] [Ribeiro, M. T. et al. (2020). Beyond Accuracy. Behavioral Testing of NLP Models with CheckList. ACL.](https://aclanthology.org/2020.acl-main.442/)

[5] [Almeida, T. A. & Gómez Hidalgo, J. M. SMS Spam Collection. UCI Machine Learning Repository.](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) [TSV mirror](https://github.com/justmarkham/pycon-2016-tutorial/blob/master/data/sms.tsv)

[6] [Sanh, V. et al. (2019). DistilBERT, a distilled version of BERT. arXiv 1910.01108.](https://arxiv.org/abs/1910.01108)

Synthetic data · [219 test messages](https://github.com/Ryvey/scam-text-detector/blob/main/data/ai_written_2026.csv) · [120 training messages](https://github.com/Ryvey/scam-text-detector/blob/main/data/synthetic_legit_train.csv) · [40 linked test texts](https://github.com/Ryvey/scam-text-detector/blob/main/data/linked_legit_test.csv) · [60 linked training texts](https://github.com/Ryvey/scam-text-detector/blob/main/data/linked_legit_train.csv)
