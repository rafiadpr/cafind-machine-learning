from evaluation.compare_absa import case_table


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

