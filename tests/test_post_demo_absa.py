import unittest
from src.absa_pipeline import ABSAPipeline

class AspectTests(unittest.TestCase):
    def setUp(self):
        self.pipeline = ABSAPipeline()

    def test_empty_text(self):
        self.assertEqual(self.pipeline.extract_aspects(''), [])

    def test_wifi_positive_and_negated(self):
        for text, expected in [('wifi cepat', 'positive'), ('wifi tidak cepat', 'negative')]:
            results = {r.aspect: r.sentiment for r in self.pipeline.extract_aspects(text)}
            self.assertEqual(results['facility'], expected)

    def test_contrasting_aspects(self):
        results = {r.aspect: r.sentiment for r in self.pipeline.extract_aspects('wifi cepat tapi harga mahal')}
        self.assertEqual(results['facility'], 'positive')
        self.assertEqual(results['price'], 'negative')

    def test_negation_and_inflections(self):
        examples = [
            ('wifi tidak berfungsi', 'facility', 'negative'),
            ('wifi enggak bisa berfungsi', 'facility', 'negative'),
            ('wifi tidak lambat', 'facility', 'positive'),
            ('colokannya tidak banyak', 'facility', 'negative'),
            ('colokannya sedikit', 'facility', 'negative'),
            ('kopi ini harganya tidak terlalu mahal', 'price', 'positive'),
            ('harganya oke', 'price', 'positive'),
            ('makanannya enak', 'food_beverage', 'positive'),
            ('harga worth it bgt', 'price', 'positive'),
            ('harga belum worth it', 'price', 'negative'),
            ('Makanan dan minumannya josjis top markotop', 'food_beverage', 'positive'),
            ('Mantul bgt makan disini', 'food_beverage', 'positive'),
            ('Makanannya murce', 'price', 'positive'),
        ]
        for review, aspect, expected in examples:
            with self.subTest(review=review):
                results = {r.aspect: r for r in self.pipeline.extract_aspects(review)}
                self.assertEqual(results[aspect].sentiment, expected)
                self.assertIn(results[aspect].evidence, review)

    def test_modifier_strength(self):
        scores = [
            self.pipeline.analyze_clause_sentiment(review, 'food_beverage')[1]
            for review in ('kopi agak enak', 'kopi cukup enak', 'kopi enak', 'kopi sangat enak')
        ]
        self.assertEqual(scores, sorted(set(scores)))
        self.assertEqual(
            self.pipeline.analyze_clause_sentiment('kopi sangat enak', 'food_beverage'),
            self.pipeline.analyze_clause_sentiment('kopi enak banget', 'food_beverage'),
        )
        self.assertGreater(
            self.pipeline.analyze_clause_sentiment('harga terlalu mahal', 'price')[1],
            self.pipeline.analyze_clause_sentiment('harga mahal', 'price')[1],
        )

    def test_price_comment_does_not_judge_the_food(self):
        results = {r.aspect: r.sentiment for r in self.pipeline.extract_aspects(
            'Kopinya hambar, tetapi harga minumannya terjangkau.'
        )}
        self.assertEqual(results, {'food_beverage': 'negative', 'price': 'positive'})
