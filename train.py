"""Train and evaluate using the fixed, manually authored holdout."""
import json
from model import ROOT, ARTIFACT, read_data, train, predict


def main():
    training = read_data(ROOT / "data/train.csv")
    testing = read_data(ROOT / "data/test.csv")
    model = train(training)
    labels = sorted(model["documents"])
    matrix = {actual: {pred: 0 for pred in labels} for actual in labels}
    for row in testing:
        result = predict(model, row["text"])
        matrix[row["label"]][result["label"]] += 1
    correct = sum(matrix[label][label] for label in labels)
    per_class = {}
    for label in labels:
        tp = matrix[label][label]
        predicted = sum(matrix[actual][label] for actual in labels)
        actual = sum(matrix[label].values())
        precision = tp / predicted if predicted else 0
        recall = tp / actual if actual else 0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
        per_class[label] = {"precision": precision, "recall": recall, "f1": f1}
    report = {
        "training_examples": len(training),
        "test_examples": len(testing),
        "accuracy": correct / len(testing),
        "macro_f1": sum(item["f1"] for item in per_class.values()) / len(labels),
        "per_class": per_class,
        "confusion_matrix_actual_by_predicted": matrix,
    }
    ARTIFACT.write_text(json.dumps(model, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (ROOT / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
