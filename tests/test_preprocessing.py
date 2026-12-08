import pytest

from scripts.preprocess import clean_text, compute_text_stats
from src.absa_pipeline import ABSAPipeline


@pytest.mark.parametrize("value", [None, "", "  "])
def test_clean_text_empty(value):
    assert clean_text(value) == ""


def test_clean_text_removes_contacts_and_expands_slang():
    trace = []
    result = clean_text("ＷｉＦｉ nggak lambat bgt https://example.test a@example.test 081234567890", trace=trace)
    assert result == "wifi tidak lambat banget"
    assert trace[0][1].startswith("ＷｉＦｉ")
    assert trace[-1][2] == result
    assert clean_text("Nggak, nyaman bgt!") == "tidak, nyaman banget!"
    assert compute_text_stats(result) == {"word_count": 4, "char_count": 24, "avg_word_len": 5.25}


def test_absa_confidence_increases_with_weight_and_is_bounded():
    pipeline = ABSAPipeline()
    weak, strong = [
        pipeline.extract_aspects(text)[0]
        for text in ("kopi agak enak", "kopi sangat enak")
    ]
    assert weak.aspect == strong.aspect == "food_beverage"
    assert weak.sentiment == strong.sentiment == "positive"
    assert 0 < weak.confidence < strong.confidence <= 1

