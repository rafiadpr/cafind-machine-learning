from evaluation.compare_absa import case_table, load_evaluation_reviews


def test_optional_example_missing_from_snapshot_keeps_other_examples(tmp_path, capsys):
    reviews = tmp_path / "reviews.csv"
    reviews.write_text("review_id,text\nkept,wifi cepat\n", encoding="utf-8")
    cases = [
        ("missing", None, "facility", "negative", "Ulasan arsip tidak ada."),
        ("kept", None, "facility", "positive", "Bukti ada di snapshot."),
        (None, "kopinya enak", "food_beverage", "positive", "Contoh sintetis."),
    ]

    result = case_table(cases, reviews)

    assert [row["Sumber"] for row in result] == ["kept", "contoh buatan"]
    assert [row["Prediksi sesudah"] for row in result] == ["positive", "positive"]
    assert "missing" in capsys.readouterr().err


def test_evaluation_uses_backup_when_export_replaced_labeled_review_ids(tmp_path):
    current = tmp_path / "reviews.csv"
    current.write_text("review_id,text\npostgres-id,wifi cepat\n", encoding="utf-8")
    backup = tmp_path / ".csv_backups" / "before_db_export_test" / "reviews.csv"
    backup.parent.mkdir(parents=True)
    backup.write_text("review_id,text\nscraper-id,wifi cepat\n", encoding="utf-8")

    assert load_evaluation_reviews(current, {"scraper-id"}) == ({"scraper-id": "wifi cepat"}, backup)
    assert load_evaluation_reviews(current, {"postgres-id"}) == ({"postgres-id": "wifi cepat"}, current)

