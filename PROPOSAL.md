# Final Project Proposal: Scam Text Detector

For my final project I'm building a scam text message detector and testing a question that matters right now: can a model trained on older scam messages still catch the newer, AI-written ones? Americans lost a record $15.9 billion to scams in 2025, and text messages were the most common way scammers first reached people. AI now makes these messages polished and typo-free, so the old ways of spotting a scam may stop working.

For data, I'll train on a public labeled SMS phishing dataset (Mishra & Soni, 2022, Mendeley Data). I'll then test on two newer sets: real phishing texts collected in 2024 by Smishtank (Timko & Rahman, 2024), and a set of current-style scams (fake toll fees, bank alerts, crypto offers) that I'll generate with an LLM and check by hand.

I'll compare three models in PyTorch: a tf-idf plus logistic regression baseline, a BiLSTM, and a fine-tuned DistilBERT. I'll measure precision, recall, and F1 on each test set to see how much performance drops on the newer scams, and then check whether adding AI-written examples to training fixes it. The project is tracked on GitHub, managed with uv, and will include a Gradio web app where you can paste a message and see the scam probability and which words drove the prediction.
