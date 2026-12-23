import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

from openpyxl import load_workbook
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.baseline_absa import ABSAPipeline as Baseline
from src.absa_pipeline import ABSAPipeline

ASPECTS = ("ambience", "facility", "price", "food_beverage")
LABELS = {"Tidak ada": "absent", "Positif": "positive", "Negatif": "negative", "Netral": "neutral"}
POLARITIES = ("positive", "negative", "neutral")
CLASSES = (*POLARITIES, "absent")


def load_evaluation_reviews(reviews_csv, review_ids):
    backups = reviews_csv.parent / ".csv_backups"
    archived = sorted(backups.glob(f"before_db_export_*/{reviews_csv.name}"), reverse=True)
    for source in (reviews_csv, *archived):
        with source.open(encoding="utf-8-sig", newline="") as stream:
            reviews = {row["review_id"]: row["text"] for row in csv.DictReader(stream)}
        if review_ids.issubset(reviews):
            return reviews, source
    raise ValueError("ID ulasan berlabel tidak lengkap di CSV saat ini maupun cadangan ekspor database.")


def load_evaluation_data(milestone, reviews_csv):
    with (milestone / "dataset-validasi-absa-f3-cafind.csv").open(encoding="utf-8-sig", newline="") as f:
        validation = [
            (row["id_validasi"], row["teks"], {a: LABELS[row[a]] for a in ASPECTS})
            for row in csv.DictReader(f)
        ]
    book = load_workbook(milestone / "hasil-evaluasi-absa-f4-cafind.xlsx", read_only=True, data_only=True)
    gold = defaultdict(dict)
    try:
        for code, review_id, aspect, label, *_ in book["Pasangan evaluasi"].iter_rows(min_row=6, values_only=True):
            if code:
                gold[code, review_id][aspect] = LABELS[label]
    finally:
        book.close()
    reviews, source = load_evaluation_reviews(reviews_csv, {review_id for _, review_id in gold})
    test = [(code, reviews[review_id], labels) for (code, review_id), labels in gold.items()]
    assert len(validation) == 24 and len(test) == 39
    assert all(set(labels) == set(ASPECTS) for _, _, labels in test)
    return {"validasi": validation, "uji": test}, source


def load_splits(milestone, reviews_csv):
    splits, _ = load_evaluation_data(milestone, reviews_csv)
    return splits


def evaluate(pipeline, reviews):
    pairs = []
    for code, review, labels in reviews:
        predictions = {r.aspect: r for r in pipeline.extract_aspects(review)}
        for aspect in ASPECTS:
            result = predictions.get(aspect)
            pairs.append({
                "id": code, "aspek": aspect, "acuan": labels[aspect],
                "prediksi": result.sentiment if result else "absent",
                "confidence": result.confidence if result else None,
                "kutipan": result.evidence if result else None,
            })
    truth, predicted = ([p[key] for p in pairs] for key in ("acuan", "prediksi"))
    polarity_pairs = [p for p in pairs if p["acuan"] != "absent"]
    actual, inferred = ([p[key] for p in polarity_pairs] for key in ("acuan", "prediksi"))
    aspects = {}
    for aspect in ASPECTS:
        subset = [p for p in pairs if p["aspek"] == aspect]
        presence = [[p[key] != "absent" for p in subset] for key in ("acuan", "prediksi")]
        aspects[aspect] = classification_report(
            *presence, labels=[False, True], target_names=["absent", "present"],
            output_dict=True, zero_division=0,
        )["present"]
        aspects[aspect]["confusion_matrix"] = confusion_matrix(*presence, labels=[False, True]).tolist()
    return {
        "jumlah_ulasan": len(reviews),
        "jumlah_pasangan": len(pairs),
        "jumlah_aspek_hadir": len(polarity_pairs),
        "accuracy": accuracy_score(truth, predicted),
        "accuracy_polaritas": accuracy_score(actual, inferred),
        "metrik_gabungan": classification_report(
            truth, predicted, labels=CLASSES, output_dict=True, zero_division=0,
        ),
        "macro_f1_aspek": sum(m["f1-score"] for m in aspects.values()) / len(ASPECTS),
        "metrik_per_aspek": aspects,
        "metrik_polaritas": classification_report(
            actual, inferred, labels=POLARITIES, output_dict=True, zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(truth, predicted, labels=CLASSES).tolist(),
        "confusion_matrix_polaritas": confusion_matrix(actual, inferred, labels=CLASSES).tolist(),
        "urutan_kelas": CLASSES,
        "prediksi": pairs,
    }


def compare(splits, baseline_only=False):
    versions = {"sebelum": Baseline()}
    if not baseline_only:
        versions["sesudah"] = ABSAPipeline()
    return {
        split: {version: evaluate(pipeline, rows) for version, pipeline in versions.items()}
        for split, rows in splits.items()
    }


def case_table(cases, reviews_csv):
    with reviews_csv.open(encoding="utf-8-sig", newline="") as f:
        originals = {row["review_id"]: row["text"] for row in csv.DictReader(f)}
    before, after = Baseline(), ABSAPipeline()
    results = []
    for review_id, example, aspect, expected, explanation in cases:
        review = originals.get(review_id) if review_id else example
        if not review:
            print(f"Contoh tambahan dilewati karena ulasan tidak tersedia: {review_id}", file=sys.stderr)
            continue
        previous = next((r for r in before.extract_aspects(review) if r.aspect == aspect), None)
        current = next((r for r in after.extract_aspects(review) if r.aspect == aspect), None)
        results.append({
            "Ulasan": review,
            "Aspek": aspect,
            "Ground truth": expected,
            "Prediksi sebelum": previous.sentiment if previous else "absent",
            "Prediksi sesudah": current.sentiment if current else "absent",
            "Confidence sebelum": previous.confidence if previous else None,
            "Confidence sesudah": current.confidence if current else None,
            "Penyebab perubahan": explanation,
            "Sumber": review_id or "contoh buatan",
        })
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("milestone", type=Path)
    parser.add_argument("reviews_csv", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--baseline-only", action="store_true")
    args = parser.parse_args()
    print("Memuat label validasi dan uji ABSA.", flush=True)
    splits, source = load_evaluation_data(args.milestone, args.reviews_csv)
    print(f"Sumber ulasan evaluasi: {source}.", flush=True)
    print("Mengevaluasi ABSA pada " + ", ".join(f"{len(rows)} ulasan {split}" for split, rows in splits.items()),
          flush=True)
    scores = compare(splits, args.baseline_only)
    if not args.baseline_only:
        cases = json.loads(Path(__file__).with_name("cases.json").read_text(encoding="utf-8"))
        scores["kasus_khusus"] = case_table(cases, source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(scores, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Evaluasi ABSA selesai.", flush=True)
