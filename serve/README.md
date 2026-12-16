# Live prediction service

The GitHub Pages dashboard is a static file. For live custom messages, the deployed copy must be built with an explicit, verified Render URL. Regular downloads stay offline. The original local app remains available with `uv run python app.py --open`.

## How the server scores a message

FastAPI selects the historical or updated checkpoints, computes scores for logistic regression, BiLSTM and DistilBERT, and scores a second copy if removing web addresses leaves a nonempty text. Both setups use the original full-precision parameters. The server uses NumPy, SciPy and the saved tokenizer to reproduce the trained models on a small CPU instance. It reads one transformer at a time. PyTorch training, model selection and the reference implementations are in `src/scam_detector`.

The live API returns scores without per-word explanations to keep latency low. The five examples use saved scores and word effects. No training is triggered by an API call. Model scores are uncalibrated. This demonstration cannot establish the safety of a message or authenticate the sender.

## Reproduce and check the export

Start with trusted, locally trained checkpoints for both setups. Use the repository root as the working directory.

```sh
uv run python -m serve.export
uv run python -m serve.verify
uv run python -m unittest serve.test_api -v
node tests/hosted.cjs
```

The export writes data files to the ignored `models/serve` directory and prints a manifest. `serve/manifest.json` pins the original study export. If you retrain, use the corresponding new predictions and update your manifest after reviewing it. Do not publish training folders, joblib files, Python pickles or user messages.

The numerical check compares all 219 original predictions and 66 paired edits across three models and two training setups. The original export passed all 1,710 checks with a maximum absolute difference below 0.000003 and no classification changes at 0.5. This tests agreement with the saved models, not their real-world accuracy.

## Deploy

The deployed API uses the `feature/live-inference` branch. The service was configured directly on Render with automatic deploys disabled. The blueprint in `render.yaml` targets one free web service. Its build expects the five checksummed files listed in the manifest as assets of a GitHub release tagged `inference-v1` in this repository. A missing or mismatched file stops deployment. For a private deployment, provision the files privately and omit the download step. The server can use `SCAMSCOPE_ASSETS` to select a different verified directory.

Run the service with one worker and access logs disabled. `GET /api/status` reports the available models. `POST /api/analyze` accepts JSON with a text field and an optional suffix of either `""` or `"_updated_synth"`. The API accepts up to 600 characters and 80 words, allows one prediction at a time and limits this demo to 30 requests per minute across visitors. Browser cross-origin access is restricted to `https://ryvey.github.io`. The API is public and does not provide authentication.

Verify the service with a fictional message and the website origin before building the hosted page. Use the service's confirmed HTTPS origin with no trailing slash.

```sh
uv run python -m scam_detector.dashboard --api-origin https://scamscope-ryvey.onrender.com --output index.html
node tests/hosted.cjs index.html
```

Publish the generated index only after testing both setups. Test once more from the public page. Roll back by publishing the standalone `ScamScope.html` as `index.html` again.

## Privacy

The app submits custom text to the hosting provider only when the visitor selects Analyze or uses Ctrl/Cmd+Enter. It sends no cookies, uses POST, and does not store message contents or log request bodies. The provider may process traffic metadata. Use fictional or redacted texts. An idle free instance may need time to start. If the server is unavailable, the hosted viewer reports that it has no prediction and keeps the recorded examples available.
