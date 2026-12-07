import json
import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.main import app
from app.services.calculator import (
    compute_bayes_posterior,
    compute_classification_metrics,
    compute_fraud_metrics,
    compute_gradient_descent_step,
    compute_odds_multiplier,
    compute_sigmoid,
    compute_softmax,
    predict_house_price,
    safe_eval_math,
    try_calculate,
)


def test_calculator_functions():
    house = predict_house_price(area_m2=70, age_years=5)
    assert house["predicted_thousands"] == 179.5
    assert house["predicted_dollars"] == 179500.0

    house_res = predict_house_price(area_m2=100, age_years=20, actual_price_k=235)
    assert house_res["predicted_thousands"] == 220.0
    assert house_res["residual_thousands"] == 15.0

    bayes_10 = compute_bayes_posterior(prior=0.10, sensitivity=0.95, false_positive_rate=0.05)
    assert round(bayes_10["posterior_percent"], 2) == 67.86

    fraud = compute_fraud_metrics(flagged=300, true_positives=95)
    assert round(fraud["precision"], 4) == 0.3167
    assert fraud["recall"] == 0.95

    cm = compute_classification_metrics(tp=80, fp=40, fn=20, tn=9860)
    assert cm["accuracy"] == 0.994

    assert compute_sigmoid(0.0)["sigmoid"] == 0.5
    sm = compute_softmax([2.0, 1.0, 0.1])["probabilities"]
    assert round(sum(sm), 5) == 1.0
    assert sm[0] > sm[1] > sm[2]

    gd = compute_gradient_descent_step(old_weight=5.0, learning_rate=0.1, gradient=2.0)
    assert gd["new_weight"] == 4.8

    assert round(compute_odds_multiplier(0.4)["odds_multiplier"], 2) == 1.49
    assert safe_eval_math("40 + 2.1 * 70 - 1.5 * 5") == 179.5


def test_try_calculate_routing_and_context_gating():
    assert try_calculate("House-price model: 70 m², 5 years old. Price?")["predicted_dollars"] == 179500.0
    assert try_calculate(
        "My 100 m2 apartment in Dhaka is 5 years old",
        chunks=[{"text": "unrelated weather summary"}],
    ) is None
    assert try_calculate("What is sigmoid(0)?")["sigmoid"] == 0.5
    assert try_calculate("Compute softmax for [2.0, 1.0, 0.1]")["probabilities"][0] > 0.65
    bayes_res = try_calculate(
        "In the medical-test example (95% sensitivity, 5% false positive rate), "
        "roughly what fraction of positive results are true cases if the disease affects 10% of people?",
        chunks=[{"text": "Definition 2.2.1 Bayes theorem disease medical test"}],
    )
    assert round(bayes_res["posterior_percent"], 2) == 67.86


def test_extracted_artifacts_integrity():
    text_data = json.loads(Path("data/extracted/extracted_text.json").read_text(encoding="utf-8"))
    tables_data = json.loads(Path("data/extracted/extracted_tables.json").read_text(encoding="utf-8"))
    figures_data = json.loads(Path("data/extracted/extracted_figures.json").read_text(encoding="utf-8"))
    chunks_data = json.loads(Path("data/extracted/chunks.json").read_text(encoding="utf-8"))

    assert len(text_data) == 48
    assert all(str(p.get("text", "")).strip() for p in text_data)

    assert len(tables_data) == 15
    assert all(t.get("headers") and t.get("rows") for t in tables_data)

    assert len(figures_data) == 18
    assert all(str(f.get("description", "")).strip() for f in figures_data)
    assert all(Path(f["image_path"]).exists() for f in figures_data)

    assert len(chunks_data) == 218
    assert all(1 <= int(c["page"]) <= 48 for c in chunks_data)
    assert sum(1 for c in chunks_data if c["type"] == "table") == 15
    assert sum(1 for c in chunks_data if c["type"] == "figure") == 18
    assert sum(1 for c in chunks_data if c["type"] == "formula") == 4


def test_fastapi_validation_and_error_handling():
    with TestClient(app) as client:
        ui_resp = client.get("/")
        assert ui_resp.status_code == 200
        assert "NidusLab PDF Chatbot" in ui_resp.text

        tbl_prev = client.get("/api/source-preview", params={"type": "table", "label": "Table A.1.1"})
        assert tbl_prev.status_code == 200
        assert len(tbl_prev.json()["rows"]) == 8

        fig_prev = client.get("/api/source-preview", params={"type": "figure", "label": "Figure 7.1.1"})
        assert fig_prev.status_code == 200
        assert fig_prev.json()["image_url"] == "/figures/Figure_7.1.1_p33.png"

        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] in ("ok", "degraded")

        empty_resp = client.post("/ask", json={"question": "   "})
        assert empty_resp.status_code == 422

        orig_gen = app.state.answer_generator
        orig_dir = app.state.store_dir

        try:
            class MockValidGenerator:
                def answer_question(self, question: str) -> dict:
                    return {
                        "answer": "No, reject (Figure 7.1.1).",
                        "sources": [
                            {
                                "section": "7.1 Decision Trees",
                                "page": 33,
                                "type": "figure",
                                "label": "Figure 7.1.1",
                            }
                        ],
                    }

            app.state.answer_generator = MockValidGenerator()
            ok_resp = client.post("/ask", json={"question": "Loan tree test?"})
            assert ok_resp.status_code == 200
            assert ok_resp.json()["sources"][0]["label"] == "Figure 7.1.1"

            class MockUnknownGenerator:
                def answer_question(self, question: str) -> dict:
                    return {
                        "answer": "I don't know. Not in the book.",
                        "sources": [],
                    }

            app.state.answer_generator = MockUnknownGenerator()
            unk_resp = client.post("/ask", json={"question": "Who won the World Cup?"})
            assert unk_resp.status_code == 200
            assert unk_resp.json()["sources"] == []

            class MockBrokenGenerator:
                def answer_question(self, question: str) -> dict:
                    raise RuntimeError("Simulated upstream LLM outage")

            app.state.answer_generator = MockBrokenGenerator()
            err_resp = client.post("/ask", json={"question": "What is bias?"})
            assert err_resp.status_code == 502

            app.state.answer_generator = None
            app.state.store_dir = "data/nonexistent_vector_store"
            missing_resp = client.post("/ask", json={"question": "What is bias?"})
            assert missing_resp.status_code == 503
        finally:
            app.state.answer_generator = orig_gen
            app.state.store_dir = orig_dir
