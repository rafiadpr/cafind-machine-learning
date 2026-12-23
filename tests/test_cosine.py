from pathlib import Path

import numpy as np

from src.sbert_embedder import SBERTModelManager, SemanticVibeEngine


def test_default_index_is_in_the_current_ml_checkout(monkeypatch):
    monkeypatch.setattr(SemanticVibeEngine, "_load_index_if_exists", lambda self: False)
    engine = SemanticVibeEngine()
    processed = Path(__file__).resolve().parents[1] / "data" / "processed"
    assert engine.embeddings_path == processed / "cafe_embeddings.npy"
    assert engine.id_map_path == processed / "cafe_id_map.json"


def test_index_cosine_preserves_normalized_vectors_and_exact_order(monkeypatch, tmp_path):
    vectors = {
        "wifi": [1.0, 0.0],
        "wifi cepat": [1.0, 0.0],
        "taman": [0.0, 1.0],
        "tanpa wifi": [-1.0, 0.0],
    }

    class Encoder:
        def encode(self, texts, *, normalize_embeddings, **options):
            assert normalize_embeddings
            return np.array([vectors[text] for text in texts])

    monkeypatch.setattr(SBERTModelManager, "get_model", lambda _: Encoder())
    paths = (tmp_path / "index.npy", tmp_path / "cafes.json")
    engine = SemanticVibeEngine(*paths)
    matrix, _ = engine.build_and_save_index([
        {"cafe_id": str(number), "document_text": text}
        for number, text in enumerate(("wifi cepat", "taman", "tanpa wifi"))
    ])
    np.testing.assert_allclose(np.linalg.norm(matrix, axis=1), [1, 1, 1])
    query, scores = SemanticVibeEngine(*paths).score_query("  wifi  ")
    np.testing.assert_array_equal(query, [1, 0])
    np.testing.assert_array_equal(scores, [1, 0, -1])

