import argparse
import json
import re
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from src import absa_pipeline as absa
from .compare_absa import ASPECTS, evaluate, load_splits


def stem_experiment(splits):
    stem = lru_cache(maxsize=None)(StemmerFactory().create_stemmer().stem)
    normalize = absa.normalize_clause
    recognized = (
        absa.LEXICON_WORDS | absa.NEGATION_TERMS | absa.MODIFIER_SCOPE
        | absa.FACILITY_AVAILABILITY_TERMS
        | {word for lexicon in absa.ASPECT_LEXICONS.values() for term in lexicon for word in term.split()}
    )

    def full(clause):
        return re.sub(r"\b\w+\b", lambda token: stem(token[0]), normalize(clause))

    def fallback(clause):
        def stem_unknown(token):
            word = token[0]
            if word in recognized:
                return word
            candidate = stem(word)
            return candidate if candidate in recognized else word

        return re.sub(r"\b\w+\b", stem_unknown, normalize(clause))

    results = {}
    for name, transform in {"penuh": full, "kata_tak_dikenal": fallback}.items():
        with patch.object(absa, "normalize_clause", transform):
            results[name] = {
                split: evaluate(absa.ABSAPipeline(), rows) for split, rows in splits.items()
            }
    examples = [
        "Wi-Fi tidak berfungsi", "Wifi tidak lambat", "kopi ini harganya tidak terlalu mahal",
        "harganya oke", "makanannya enak", "colokannya sedikit",
        "harga terjangkau", "wifi gacocok untuk nugas", "Wifi lemot banget",
    ]
    return {
        "versi_sastrawi": version("Sastrawi"), "hasil": results,
        "contoh": [{"ulasan": row, "aktif": normalize(row), "penuh": full(row),
                    "kata_tak_dikenal": fallback(row)} for row in examples],
    }


class Classifier:
    def __init__(self, vectorizer, models):
        self.vectorizer = vectorizer
        self.models = models

    def extract_aspects(self, review):
        features = self.vectorizer.transform([review])
        predictions = []
        for aspect, model in self.models.items():
            sentiment = model.predict(features)[0]
            if sentiment != "absent":
                predictions.append(SimpleNamespace(
                    aspect=aspect, sentiment=sentiment, confidence=None, evidence=None,
                ))
        return predictions


def alternatives(splits):
    test_keys = {" ".join(review.casefold().split()) for _, review, _ in splits["uji"]}
    train = [
        (code, review, label) for code, review, label in splits["validasi"]
        if " ".join(review.casefold().split()) not in test_keys
    ]
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), sublinear_tf=True)
    features = vectorizer.fit_transform([review for _, review, _ in train])
    models = {}
    for method, factory in {"naive_bayes": MultinomialNB, "svm_linear": LinearSVC}.items():
        classifiers = {}
        for aspect in ASPECTS:
            labels = [gold[aspect] for _, _, gold in train]
            classifiers[aspect] = factory().fit(features, labels)
        models[method] = evaluate(Classifier(vectorizer, classifiers), splits["uji"])
    return {"jumlah_latih": len(train), "id_latih": [r[0] for r in train], "hasil_uji": models}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("milestone", type=Path)
    p.add_argument("reviews", type=Path)
    p.add_argument("output", type=Path)
    options = p.parse_args()
    splits = load_splits(options.milestone, options.reviews)
    report = {"sastrawi": stem_experiment(splits), "alternatif_ujung_ke_ujung": alternatives(splits)}
    options.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
