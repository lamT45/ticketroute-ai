"""A small, dependency-free multinomial Naive Bayes text classifier."""
import collections
import csv
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ARTIFACT = ROOT / "model.json"
INTENT_CUES = {
    "billing": ["charged", "payment", "invoice", "credit card", "billing", "receipt"],
    "delivery": ["never arrived", "not arrived", "tracking", "courier", "shipment", "parcel", "delivery"],
    "returns": ["refund", "return", "exchange", "send back", "replacement"],
    "technical": ["crash", "crashes", "freezes", "login", "log in", "sign in", "password", "error"],
}


def tokenize(text):
    return re.findall(r"[a-z]+", text.lower())


def read_data(path):
    with open(path, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def train(rows, alpha=1.0):
    if not rows or alpha <= 0:
        raise ValueError("Training requires rows and positive smoothing.")
    documents = collections.Counter()
    counts = collections.defaultdict(collections.Counter)
    vocabulary = set()
    for row in rows:
        words = tokenize(row["text"])
        label = row["label"]
        documents[label] += 1
        counts[label].update(words)
        vocabulary.update(words)
    if not vocabulary:
        raise ValueError("Training vocabulary is empty.")
    return {
        "alpha": alpha,
        "intent_cues": INTENT_CUES,
        "vocabulary": sorted(vocabulary),
        "documents": dict(documents),
        "counts": {label: dict(words) for label, words in counts.items()},
    }


def predict(model, text):
    vocabulary = set(model["vocabulary"])
    words = collections.Counter(word for word in tokenize(text) if word in vocabulary)
    scores = {}
    contributions = {}
    total_docs = sum(model["documents"].values())
    alpha = model["alpha"]
    for label, doc_count in model["documents"].items():
        counts = model["counts"][label]
        denominator = sum(counts.values()) + alpha * len(vocabulary)
        terms = {
            word: frequency * math.log((counts.get(word, 0) + alpha) / denominator)
            for word, frequency in words.items()
        }
        contributions[label] = terms
        scores[label] = math.log(doc_count / total_docs) + sum(terms.values())
    maximum = max(scores.values())
    weights = {label: math.exp(score - maximum) for label, score in scores.items()}
    normalizer = sum(weights.values())
    probabilities = {label: value / normalizer for label, value in weights.items()}
    winner = max(probabilities, key=probabilities.get)
    # Show evidence relative to the strongest competing class.
    rivals = [label for label in scores if label != winner]
    rival = max(rivals, key=scores.get) if rivals else winner
    evidence = sorted(
        ((word, contributions[winner][word] - contributions[rival][word]) for word in words),
        key=lambda item: item[1], reverse=True,
    )
    ranked = sorted(probabilities.values(), reverse=True)
    normalized = " " + " ".join(tokenize(text)) + " "
    detected = [label for label, cues in model["intent_cues"].items()
                if any(" " + cue + " " in normalized for cue in cues)]
    if not words:
        review_reason = "No recognized words"
    elif len(detected) > 1:
        review_reason = "Multiple intent cues"
    elif len(words) < 2 or not evidence or evidence[0][1] < 0.5:
        review_reason = "Too little evidence"
    elif ranked[0] < 0.8 or (len(ranked) > 1 and ranked[0] - ranked[1] < 0.25):
        review_reason = "Uncertain or mixed intent"
    else:
        review_reason = None
    return {
        "label": winner,
        "decision": "review" if review_reason else "route",
        "review_reason": review_reason,
        "probabilities": probabilities,
        "evidence": [{"word": word, "weight": round(weight, 3)}
                     for word, weight in evidence[:6] if weight > 0],
        "compared_with": rival,
        "recognized_tokens": sum(words.values()),
    }


def load_model():
    return json.loads(ARTIFACT.read_text(encoding="utf-8"))
