# Class discussion notes

## A short demo

1. Open **ScamScope.html** and select Delivery under Updated. DistilBERT scores the linked example at 99.7%. Remove the link. The score drops to 4.4% and the three models disagree.
2. Select Family. The intended scam gets no flags. Ask what information a person would need to verify the sender.
3. Open **Link lab**. Of 66 linked synthetic scams, updated DistilBERT catches 65 before deletion and 16 after. The historical model catches 65 and 64, but it also flags 60 of 110 legitimate messages on the full synthetic test.
4. Explain the five pairs of new BiLSTMs. Removing links from half of the gateway training messages improves edited recall by 32.7 percentage points. False alarms rise by 6.2 points. A product decision depends on how users experience both errors.

## Questions worth preparing for

**Why use deep learning if logistic regression catches more synthetic scams?**

At 0.50 the logistic model catches 87, versus 78 for DistilBERT. It flags 23 legitimate texts to DistilBERT's one. Compare false positives, ranking quality and recall together. Scores are uncalibrated and 0.50 may not be optimal.

**Why is the 2023 comparison restricted?**

Every message is a phishing positive containing a web address. The URL rule catches all of them. No legitimate messages means false alarms and operational precision cannot be estimated. The comparison uses 417 shared texts to avoid rewarding different test inputs.

**Why did the LSTM improve on edited messages?**

Reducing the availability of the link cue is consistent with greater reliance on other features. The intervention can also change the vocabulary, learned embeddings and selected epoch. It cannot identify a unique mechanism. The held-out test set informed the follow-up question, so the intervention needs new data for confirmation.

**What exactly did the agent help with?**

Claude built the earlier pipeline, models and Gradio prototype. Codex compared the saved scores, tested deletion, found the gateway discrepancy, added matched training and developed the dashboard. Review the Git commits and describe what you personally checked. Do not claim a manual review you have not done.

## Read the code in this order

Start with one row of the synthetic test CSV. Follow it through data.py, evaluate.py and the evaluation loop. In lstm.py, locate the token IDs, embedding, bidirectional LSTM, padding mask, max pooling and output logit. In bert.py, identify the pretrained encoder and the weighted loss. Then compare ablation.py (test input changes) with robustness.py (training data changes). Finally inspect the scores in results/paired_links.csv and compare them with the dashboard.
