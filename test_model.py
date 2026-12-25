import json
import threading
import unittest
import urllib.error
import urllib.request
from http.server import HTTPServer

import app
from model import ROOT, load_model, predict, read_data, train


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = load_model()

    def test_training_is_reproducible(self):
        self.assertEqual(self.model, train(read_data(ROOT / "data/train.csv")))

    def test_routing_and_scores(self):
        result = predict(self.model, "My credit card payment was declined")
        self.assertEqual(result["label"], "billing")
        self.assertAlmostEqual(sum(result["probabilities"].values()), 1.0)
        self.assertTrue(result["evidence"])

    def test_unknown_words_are_detected(self):
        result = predict(self.model, "xyzzy qwerty")
        self.assertEqual(result["recognized_tokens"], 0)
        self.assertEqual(result["decision"], "review")

    def test_payment_in_app_routes_to_billing(self):
        result = predict(self.model, "My payment failed in the app")
        self.assertEqual(result["label"], "billing")
        self.assertEqual(result["decision"], "route")

    def test_mixed_intent_goes_to_review(self):
        result = predict(self.model, "I was charged for an order that never arrived")
        self.assertEqual(result["decision"], "review")
        self.assertEqual(result["review_reason"], "Multiple intent cues")

    def test_holdout_has_no_exact_overlap(self):
        train_text = {row["text"].lower() for row in read_data(ROOT / "data/train.csv")}
        test_text = {row["text"].lower() for row in read_data(ROOT / "data/test.csv")}
        self.assertFalse(train_text & test_text)

    def test_http_demo(self):
        app.MODEL = self.model
        with HTTPServer(("127.0.0.1", 0), app.Handler) as server:
            worker = threading.Thread(target=server.serve_forever, daemon=True)
            worker.start()
            base = f"http://127.0.0.1:{server.server_port}"
            try:
                with urllib.request.urlopen(base) as response:
                    self.assertIn(b"Classification desk", response.read())
                request = urllib.request.Request(
                    base + "/predict",
                    data=json.dumps({"text": "My parcel is late"}).encode(),
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(request) as response:
                    self.assertEqual(json.load(response)["label"], "delivery")
            finally:
                server.shutdown()
                worker.join()


if __name__ == "__main__":
    unittest.main()
