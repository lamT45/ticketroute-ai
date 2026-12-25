# TicketRoute AI

An explainable NLP classifier that routes customer support messages to billing, delivery, returns, or technical teams. The project includes a trained model, a browser demo, evaluation artifacts, and automated tests.

## Run locally

Open `demo.html` directly in a browser for the standalone demo. It includes the trained model and runs entirely in the browser.

To rebuild it after training, run `python build_standalone.py`.

## Run the HTTP version

Requires Python 3.9 or later. No third-party packages are needed.

```bash
python app.py
```

Open http://localhost:8000 for the HTTP version. Enter a message or select an example to view the suggested team, score distribution, and supporting words.

## Reproduce the results

```bash
python train.py
python -m unittest -v
```

Training writes `model.json` and `evaluation.json`. Then run `python build_standalone.py` to regenerate `demo.html`. The fixed split contains 56 manually authored training messages and 16 separate test messages. The recorded accuracy and macro F1 are both 1.00 on this small holdout.

If Node.js is available, run `node test_standalone.cjs` to check the standalone UI logic and compare its predictions with Python.

## Model design

The classifier uses multinomial Naive Bayes with Laplace smoothing. It learns class priors and word counts from the training set. Inference combines log likelihoods and normalizes scores. The explanation ranks words by their log-likelihood contribution relative to the runner-up class.

The routing policy sends messages to manual review when there are no recognized words, multiple explicit intent cues, too little evidence, or a small score margin. These rules are illustrative and require tuning on real tickets. Evaluation metrics describe the classifier before this review policy is applied.

The local HTTP interface serves the demo and accepts JSON messages at `/predict`. The model is loaded once at startup.

## Limitations and next steps

The dataset is small, manually authored, and contains similar vocabulary across splits. Perfect performance on 16 examples provides little evidence of real-world generalization. Scores are uncalibrated, unknown words are ignored, and the model cannot reliably handle multiple intents or unseen categories.

For a production experiment, collect appropriately licensed and de-identified tickets, split by time or customer, compare against a stronger baseline, evaluate calibration and per-class errors, and validate the human-review policy on real cases.

## Project files

| File | Purpose |
| --- | --- |
| `model.py` | Training and inference |
| `train.py` | Reproducible evaluation |
| `data/` | Fixed training and test splits |
| `model.json` | Trained model |
| `evaluation.json` | Metrics and confusion matrix |
| `app.py`, `index.html` | Local interactive demo |
| `demo.html`, `build_standalone.py` | Offline browser demo and builder |
| `test_model.py` | Model and HTTP smoke tests |
| `test_standalone.cjs` | Standalone and Python parity checks |
| `LINKEDIN.md` | Profile and post draft |
