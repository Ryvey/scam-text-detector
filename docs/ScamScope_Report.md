# How much does a scam detector rely on links?

Ryvey Rahman · Columbia University · APAN 5910 Applied Deep Learning & AI · Fall 2026

[Open ScamScope](https://ryvey.github.io/scam-text-detector/) · [GitHub repository](https://github.com/Ryvey/scam-text-detector/tree/feature/live-inference) · [Trained model files](https://github.com/Ryvey/scam-text-detector/releases/tag/inference-v1)

## Why I chose this problem

I have been scammed a few times by bots online. I thought it would be a good idea if my app could be built into some devices or downloaded so that people could be made aware of scams, especially older adults.

One simulated message begins with “Hi Mom.” Someone using a new number asks for help paying a bill. All three updated models let it through. To a recipient deciding whether to send money, a low score could be dangerously reassuring. What cues do these classifiers actually use to raise a warning?

> Updated DistilBERT caught 65 of 66 simulated scams with links. After the addresses were removed, it caught 16.

## What earlier work helps explain

Salman, Ikram and Kaafar [1] found URLs in 13% of the spam they studied from 2012 to 2017 and 37% from 2018 to 2023. In my 2023 comparison, all 417 messages contained a web address. That gap raises a sampling question. Their study covered broader spam, while my sample contains only phishing messages from public gateways. Treating 100% as the next point in their trend would confuse a change in the sample with a change over time.

Nahapetyan and colleagues [2] grouped 67,991 phishing messages into 35,128 campaigns using content similarity. My simpler filter can leave related templates in the sample. A model that recognizes one recurring message pattern could therefore earn credit many times. Repeated templates could also make the uncertainty interval on page 3 too narrow.

Geirhos and colleagues [3] describe how a model can learn an easy cue that fails when conditions change. Inspired by the behavioral tests in CheckList [4], I asked two questions. Would the same classifier still flag a message if its link disappeared? Could changing the training examples reduce that dependence without increasing false alarms?

---

# Data, training and evaluation

## Three sources with different roles

**Historical SMS.** After removing exact duplicate texts from the UCI collection [5], a stratified split with seed 42 allocated 3,618 messages to training, 775 to validation and 776 to testing. The positive class includes advertising, so spam is an imperfect proxy for fraud.

**Gateway phishing.** A heuristic selected likely English messages. To reduce repetition, the pipeline grouped messages by the first 40 letters left after processing links and numbers. The 2022 pool supplied 1,113 training examples. Two saved 2023 snapshots had 425 examples each, with eight unique to each. I compared the 417 shared texts after checking labels. The revised pipeline resolves timestamp ties deterministically.

**Synthetic messages.** An LLM generated 109 scams and 110 legitimate test messages, plus 120 legitimate training messages with no exact test matches. The “2026” label describes a writing style. The original prompts were incompletely recorded, so the saved files define the experiment. This sample cannot establish real inbox prevalence.

## What the models learned

I compared a web-address rule with TF-IDF logistic regression on individual words and word pairs, a PyTorch BiLSTM trained from scratch and a fine-tuned DistilBERT [6]. The BiLSTM learns 100-dimensional word embeddings, reads in both directions with 64 hidden units each and max-pools over words. Both neural models used class-weighted losses. Historical validation F1 selected the best of ten BiLSTM epochs or three transformer epochs.

I trained each model four ways using historical texts alone, either addition, or both additions. The table uses both additions and a 0.50 cutoff. Logistic regression caught nine more scams than DistilBERT and issued 22 more false alarms.

| Classifier | Caught / 109 | False alerts / 110 | Precision | F1 | ROC AUC |
|---|---:|---:|---:|---:|---:|
| Link rule | 66 | 2 | 97.1% | .746 | .794 |
| Logistic regression | 87 | 23 | 79.1% | .795 | .839 |
| BiLSTM | 85 | 15 | 85.0% | .813 | .869 |
| DistilBERT | 78 | 1 | 98.7% | .830 | .913 |

*Table 1. Synthetic test results for single checkpoints. F1 balances precision and recall. ROC AUC measures ranking across thresholds. The rule has only one operating point.*

## Checking for overlap

No historical validation or test text exactly matched training. Lowercasing and trimming outer spaces exposed six validation matches and three test matches, all three spam. Excluding the three changed historical logistic recall from 93/98 (94.9%) to 90/95 (94.7%). The [audit](https://github.com/Ryvey/scam-text-detector/blob/feature/live-inference/results/split_audit.json) holds scores fixed. Validation overlap could still affect checkpoint selection.

---

# What changes when a link disappears?

## A benchmark that rewards a simple rule

Historical logistic regression caught 62.1% of the shared gateway scams. With both training additions, recall reached 94.7% for logistic regression, 98.8% for BiLSTM and 98.1% for DistilBERT. A rule that flagged every web address caught all 417. With no legitimate texts in this set, even a model that always sounded the alarm would score perfectly on recall.

The synthetic test exposed the cost of false alarms. Historical DistilBERT caught 95 scams and flagged 60 legitimate messages. Adding only gateway scams left 58 false alarms. Adding both sources reduced false alarms to one, but scam detections fell to 78.

## Removing links at test time

I took all 66 synthetic scams that matched the web-address pattern, deleted the matched spans and scored the edited texts with the same weights and cutoff. Updated DistilBERT lost 49 detections and gained none. Recall fell by **74.2 percentage points**. A 95% paired bootstrap interval put the decline between 63.6 and 84.8 points.

![Detections on the same 66 scams with and without links](../figures/fig7_links.png)

*Figure 1. Each row uses one checkpoint. Updated models include both training additions. The interval for updated DistilBERT resamples 66 message pairs 10,000 times. It excludes variation from retraining and assumes independent pairs, which similar templates could violate.*

## Where the experiment stops

In the dashboard’s delivery example, updated DistilBERT scored a request to confirm a missing house number at 99.7% with the link and 4.4% without it. On the other 43 synthetic scams, written without links from the outset, it caught only 13. Those scenarios differ in content, so the second comparison is descriptive.

The historical transformer lost just one detection on the paired test, yet it also flagged over half the legitimate texts. Stability alone is a poor reason to choose it. Deletion can also change the grammar or remove the requested action. The experiment measures sensitivity to that edit. It cannot establish that the model uses links exclusively.

In a separate live demo, a fictional study invitation with a link scored 99.1% on updated DistilBERT. Without the link it scored 1.1%. This false alarm falls outside the 219 test messages.

---

# Training for fewer links

For each seed from 1 to 5, I trained two new BiLSTMs on the revised split. One kept the training texts intact. The other removed links from 556 randomly selected 2022 phishing messages. Row order, labels and training settings stayed fixed within each pair.

![Effects of changing the training texts in five matched trials](../figures/fig8_trials.png)

*Figure 2. Thin lines join matched seeds. Bold lines show means. The panels use different scales. Recall uses 66 edited scams and false alarms use the original 110 legitimate texts.*

Edited recall rose from 52.1% to 84.8%. False alarms rose in every pair, averaging 5.8% before and 12.0% after. Mean F1 on the original 219 texts barely moved, from .835 to .834. The test results inspired this experiment. A stronger follow-up would use fresh, consented examples with and without links in both classes, grouped by campaign.

## Working with coding agents

Claude was fairly simple to use, but I thought the app looked underwhelming. It helped me build the training pipeline and a Gradio demo that highlighted influential words. I had to select one model at a time, which made it hard to spot disagreements.

I first asked Codex to improve how the app looked. When I clicked my GitHub link, I saw Python code. Even after we published the website, it could only check new texts for links. Someone worried about a text they just received needs to check that particular message. I asked for live predictions. Now the app shows all three scores side by side.

Codex also helped audit the results, run the link experiments and draft this report. Two files each had 425 messages, yet only 417 matched. That taught me to ask which examples an agent compared. I learned to ask a similar question about the demo. What actually runs when someone types a new message?

## How to try the live models

In [ScamScope](https://ryvey.github.io/scam-text-detector/), choose Clear, enter a fictional text and select Analyze message. Five examples use saved scores. New texts go to FastAPI on Render, which runs the trained weights with NumPy and SciPy. In 1,710 [comparisons with reference scores](https://github.com/Ryvey/scam-text-detector/blob/feature/live-inference/serve/README.md), every decision at 0.50 agreed and the largest score difference was below 0.000003. This checks the implementation. Scores cannot verify a sender.

## References and data

[1] [Salman, M., Ikram, M. & Kaafar, M. A. (2024). Investigating Evasive Techniques in SMS Spam Filtering. IEEE Access.](https://doi.org/10.1109/ACCESS.2024.3364671)

[2] [Nahapetyan, A. et al. (2024). On SMS Phishing Tactics and Infrastructure. IEEE S&P.](https://robocall.science/publication/sp24/) [Gateway data](https://github.com/wspr-ncsu/sms-phishing)

[3] [Geirhos, R. et al. (2020). Shortcut Learning in Deep Neural Networks. Nature Machine Intelligence.](https://doi.org/10.1038/s42256-020-00257-z)

[4] [Ribeiro, M. T. et al. (2020). Beyond Accuracy. Behavioral Testing of NLP Models with CheckList. ACL.](https://aclanthology.org/2020.acl-main.442/)

[5] [Almeida, T. A. & Gómez Hidalgo, J. M. SMS Spam Collection. UCI Machine Learning Repository.](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) [TSV mirror](https://github.com/justmarkham/pycon-2016-tutorial/blob/master/data/sms.tsv)

[6] [Sanh, V. et al. (2019). DistilBERT, a distilled version of BERT. arXiv 1910.01108.](https://arxiv.org/abs/1910.01108)

Synthetic data · [219 test messages](https://github.com/Ryvey/scam-text-detector/blob/feature/live-inference/data/ai_written_2026.csv) · [120 training messages](https://github.com/Ryvey/scam-text-detector/blob/feature/live-inference/data/synthetic_legit_train.csv)
