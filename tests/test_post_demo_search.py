from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from src.sbert_embedder import SemanticVibeEngine, SBERTModelManager

class FixedEncoder:
    # Deterministic vectors test filtering/index behavior, not model quality.
    def encode(self, texts, **kwargs):
        return np.array([[1.0, 0.0] for text in texts])

class FilterTests(unittest.TestCase):
    def test_reload_and_multiple_filters(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(SBERTModelManager, 'get_model', return_value=FixedEncoder()):
            embeddings = Path(directory) / 'vectors.npy'
            mapping = Path(directory) / 'ids.json'
            engine = SemanticVibeEngine(embeddings, mapping)
            engine.build_and_save_index([
                dict(cafe_id='a', name='Cafe A', document_text='Cafe A', absa_profile={'facility': 'positive', 'price': 'positive'}, sample_reviews=['Wifi kencang dan harga murah untuk mahasiswa.']),
                dict(cafe_id='b', name='Cafe B', document_text='Cafe B', absa_profile={'facility': 'negative', 'price': 'positive'}),
                dict(cafe_id='c', name='Cafe C', document_text='Cafe C', absa_profile={'facility': 'positive', 'price': 'negative'}),
            ])
            loaded = SemanticVibeEngine(embeddings, mapping)
            results = loaded.search_vibe('wifi', aspect_filters={'facility': 'positive'})
            self.assertEqual([r['cafe_id'] for r in results], ['a', 'c'])
            self.assertEqual(loaded.search_vibe(''), [])
            results = loaded.search_vibe('wifi', aspect_filters={'facility': 'positive', 'price': 'positive'})
            self.assertEqual([r['cafe_id'] for r in results], ['a'])
            self.assertEqual(results[0]['final_score'], 1.24)
            self.assertTrue(results[0]['highlights'])
            self.assertEqual(loaded.search_vibe('Cafe C', limit=1)[0]['cafe_id'], 'c')
            with self.assertRaises(ValueError):
                loaded.search_vibe('wifi', limit=0)
                
    def test_document_includes_positive_facility(self):
        document = SemanticVibeEngine.construct_cafe_document(
            {"name": "Cafe A"},
            [],
            {"facility": "positive"},
        )

        self.assertIn("wifi kencang", document)

    def test_generic_words_do_not_boost_a_cafe_name(self):
        engine = SemanticVibeEngine()
        engine.cafe_records = [
            {'cafe_id': 'a', 'name': 'Cafe Arunika', 'address': '', 'rating': 5,
            'review_count': 1, 'categories': []},
            {'cafe_id': 'b', 'name': 'Senja', 'address': '', 'rating': 5,
            'review_count': 1, 'categories': []},
        ]
        engine.embeddings = np.array([[0.6, 0.8], [0.7, 0.714]])
        with patch.object(SBERTModelManager, 'get_model', return_value=FixedEncoder()):
            results = engine.search_vibe('cafe untuk ngedate')
            self.assertEqual([item['cafe_id'] for item in results], ['b', 'a'])
            self.assertEqual(results[1]['final_score'], 0.6)
            self.assertEqual(engine.search_vibe('Arunika Cafe', limit=1)[0]['cafe_id'], 'a')
