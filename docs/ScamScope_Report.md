# How much does a scam detector rely on links?

Ryvey Rahman · Columbia University · APAN 5910 Applied Deep Learning & AI · Fall 2026

## Why I chose this problem

I have been scammed a few times by bots online. I thought it would be a good idea if my app could be built into some devices or downloaded so that people could be made aware of scams, especially older adults.

A text that appears to be from a family member illustrates the difficulty. One simulated message starts with “Hi Mom” and asks for help paying a bill from a new phone number. All three updated classifiers let it through. For someone deciding whether to send money, a reassuring label on that message could be more consequential than a missed advertisement.

## Research question

Can a model trained on historical SMS spam recognize newer phishing messages, and how much does its performance depend on a web address? ScamScope compares three learned classifiers with a simple rule. It then changes one feature of the same messages and tests whether changing the training data improves performance.

The strongest result came from the updated DistilBERT model. It detected 65 of 66 linked synthetic scams. Removing the addresses reduced that count to 16. A follow-up training experiment improved the BiLSTM’s performance on the edited messages, but more legitimate texts triggered warnings.

## How earlier research shaped the study

Salman, Ikram and Kaafar [1] studied changes in SMS spam over time and tested the robustness of filtering methods. That work motivated the comparison across message sources. The UCI collection [2] combines spam and ordinary messages, while the gateway dataset from Nahapetyan and colleagues [3] contains phishing examples. This difference makes a purely temporal interpretation difficult.

Geirhos and colleagues [4] describe how a predictive shortcut can fail when a familiar cue changes. Ribeiro and colleagues [5] demonstrate how behavioral tests can reveal failures hidden by an aggregate score. I applied these ideas by comparing each linked message with a version that kept the surrounding words. This paired test asks a narrower question than comparing two unrelated collections.

---

# Data, training and evaluation

## Three sources with different roles

After removing exact duplicates from the UCI mirror, I used a stratified split with seed 42. Of 5,169 messages, 3,618 went to training, 775 to validation and 776 to testing. The historical positive label means spam, which includes advertising as well as potential fraud.

For the gateway data, an English-language heuristic and a fingerprint based on the first 40 letters after link and number processing reduced repeated messages. The 2022 pool contributed 1,113 phishing texts. Two saved 2023 snapshots each contained 425 messages, with eight unique to each. I compared only the 417 shared texts after matching exact content and labels. The revised pipeline also breaks timestamp ties deterministically.

The synthetic test set contains 109 scams and 110 legitimate texts, including delivery notices, login codes and conversational messages. A separate set of 120 synthetic legitimate texts supplied training examples. The two files share no exact messages. “2026 style” describes the intended writing style. The messages were generated with an LLM and do not represent a random sample of an inbox.

## What the models learned from

The baseline uses TF-IDF word unigrams and bigrams with logistic regression. A PyTorch BiLSTM trained from scratch embeds words in 100 dimensions, reads both directions with 64 hidden units each, and pools the strongest activations. A fine-tuned DistilBERT [6] provides a pretrained transformer comparison. The neural models used class-weighted losses and the best historical validation F1 over ten BiLSTM epochs or three transformer epochs.

Each classifier trained on historical data alone, then with either or both additions. The table shows the updated checkpoints with both additions, plus a rule that flags any detected web address. The decision threshold was 0.50.

| Classifier | Caught / 109 | False alerts / 110 | Precision | F1 | AUC |
|---|---:|---:|---:|---:|---:|
| Link rule | 66 | 2 | 97.1% | .746 | .794 |
| Logistic regression | 87 | 23 | 79.1% | .795 | .839 |
| BiLSTM | 85 | 15 | 85.0% | .813 | .869 |
| DistilBERT | 78 | 1 | 98.7% | .830 | .913 |

*Table 1. Synthetic test results for individual checkpoints. F1 balances precision and recall. ROC AUC measures ranking across thresholds. The link rule makes a binary decision.*

The updated logistic model caught nine more scams than DistilBERT but produced 22 more false alerts. A user deciding whether to trust repeated warnings would experience both sides of that difference.

---

# What changes when a link disappears?

## A benchmark that rewards a simple rule

Historical logistic regression recalled 94.9% of held-out UCI spam and 62.1% of the shared gateway scams. Its updated version reached 94.7% on the gateway set. The updated BiLSTM and DistilBERT reached 98.8% and 98.1%. Yet a simple domain rule caught all 417. Every gateway example was a positive with a web address, so the set could not measure false alarms.

The synthetic set exposed the cost of that apparent success. Historical DistilBERT caught 95 scams but flagged 60 legitimate messages. Adding only gateway scams left 58 false alarms. Adding both kinds of training data lowered false alarms to one, while scam detections fell to 78. That tradeoff matters for anyone who depends on routine account notifications.

## Paired link deletion

I selected all 66 synthetic scams that matched the fixed URL or domain pattern, removed each matched span, and rescored the same texts. The cutoff and model weights stayed fixed. The updated transformer lost 49 detections and gained none. Its recall fell 74.2 percentage points, with a 95% paired bootstrap interval of 63.6 to 84.8 points for the decline.

![Detection before and after removing links](../figures/fig7_links.png)

*Figure 1. Single checkpoints on the same 66 pairs. “Updated” includes both training additions. The reported interval resamples message pairs 10,000 times and excludes variation from retraining.*

In the dashboard’s delivery example, a request to confirm a missing house number scored 99.7% with the link and 4.4% without it. A second check used the 43 synthetic scams written without web addresses from the outset. Updated DistilBERT caught only 13 of them. Those scenarios also differ in content, so this comparison is descriptive.

The historical transformer lost just one detection. Its frequent false alarms offer a reason to be cautious about interpreting that stability. Deletion can also change grammar, urgency or the action a recipient is asked to take. The result establishes sensitivity to this edit, without establishing that a model relies exclusively on links.

---

# Training for fewer links

Five paired BiLSTM runs tested a possible remedy. For each seed from 1 to 5, I kept the same rows, labels and training settings. In one arm, I removed web addresses from 556 randomly selected gateway training messages. Each pair used the revised deterministic split. These are new runs, separate from the original checkpoints in Table 1.

![Paired training intervention](../figures/fig8_trials.png)

*Figure 2. Thin lines connect matched seeds. Bold lines show means. The panels use different scales. Recall uses 66 edited scams and false alarms use 110 original legitimate texts.*

Edited recall rose from 52.1% to 84.8%. False alarms also rose in all five pairs, from 5.8% to 12.0% on average. Full-set mean F1 barely changed, from .835 to .834. This intervention trades more warnings for better coverage. Because the original results inspired the experiment, the next test should use independently collected, consented examples with and without links in both classes.

## Working with coding agents

Claude was fairly simple to use, and I think it made the visualization of the app look underwhelming. The first interface showed only one model at a time. Showing the scores together makes it easier to see where models disagree.

Claude helped build the original training pipeline and demo. Codex helped audit the saved results, align the gateway messages, run the paired experiments, redesign the dashboard and draft this report. The audit exposed a limitation that the headline recall numbers hid. The revised app shows disagreements and missed examples and warns that a low score cannot verify a sender.

## References and data

[1] [Salman, M., Ikram, M. & Kaafar, M. A. (2024). Investigating Evasive Techniques in SMS Spam Filtering. IEEE Access.](https://doi.org/10.1109/ACCESS.2024.3364671)

[2] [Almeida, T. A. & Gómez Hidalgo, J. M. SMS Spam Collection. UCI Machine Learning Repository.](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)

[3] [Nahapetyan, A. et al. (2024). On SMS Phishing Tactics and Infrastructure. IEEE S&P. Data and paper.](https://github.com/wspr-ncsu/sms-phishing)

[4] [Geirhos, R. et al. (2020). Shortcut Learning in Deep Neural Networks. Nature Machine Intelligence.](https://doi.org/10.1038/s42256-020-00257-z)

[5] [Ribeiro, M. T. et al. (2020). Beyond Accuracy. Behavioral Testing of NLP Models with CheckList. ACL.](https://aclanthology.org/2020.acl-main.442/)

[6] [Sanh, V. et al. (2019). DistilBERT, a distilled version of BERT. arXiv 1910.01108.](https://arxiv.org/abs/1910.01108)

Synthetic data in the repository · data/ai_written_2026.csv and data/synthetic_legit_train.csv
