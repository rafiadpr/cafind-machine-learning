"""
Cafind — Text Preprocessing Pipeline
======================================
Cleans and normalizes raw review text for:
  1. IndoBERT fine-tuning (ABSA)
  2. SBERT embedding generation (semantic search)

Run after scraping / loading your dataset:
    python scripts/preprocess.py

Output:
    data/processed/cafes_clean.csv     — Cafe metadata, deduplicated
    data/processed/reviews_clean.csv   — Cleaned reviews with text stats
    data/processed/absa_train.csv      — ABSA training-ready format

Indonesian NLP notes:
    - CSV cleaning preserves word forms for downstream analysis
    - Slang/informal words are normalized via a custom slang dictionary
    - Emojis are converted to text sentiment markers, not stripped
      (emojis carry strong sentiment signals in Indonesian reviews)
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
import unicodedata
from pathlib import Path



# ─── Paths ────────────────────────────────────────────────────────────────────

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_RAW = BASE_DIR / "data" / "raw"
DATA_PROCESSED = BASE_DIR / "data" / "processed"

# ─── Logging ──────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("cafind.preprocess")

# ─── Indonesian Slang Dictionary (Informal → Formal) ─────────────────────────
# Common informal Indonesian words used in cafe reviews.
# This is intentionally short — extend it based on your corpus.

SLANG_MAP = {
    "gak": "tidak",
    "ga": "tidak",
    "g": "tidak",
    "nggak": "tidak",
    "ngga": "tidak",
    "gk": "tidak",
    "tp": "tapi",
    "tpi": "tapi",
    "udh": "sudah",
    "udah": "sudah",
    "blm": "belum",
    "blom": "belum",
    "bgt": "banget",
    "bngt": "banget",
    "bgt": "banget",
    "skrg": "sekarang",
    "sdh": "sudah",
    "sy": "saya",
    "ak": "aku",
    "gue": "aku",
    "gw": "aku",
    "krn": "karena",
    "karna": "karena",
    "krena": "karena",
    "klo": "kalau",
    "klu": "kalau",
    "kl": "kalau",
    "hrs": "harus",
    "sm": "sama",
    "bisa di": "bisa",
    "bs": "bisa",
    "yg": "yang",
    "dgn": "dengan",
    "dg": "dengan",
    "utk": "untuk",
    "tdk": "tidak",
    "jg": "juga",
    "lg": "lagi",
    "sdg": "sedang",
    "dr": "dari",
    "pd": "pada",
    "ttg": "tentang",
    "org": "orang",
    "tmpt": "tempat",
    "tmpat": "tempat",
    "wkwk": "",           # Laughter filler — remove
    "wkwkwk": "",
    "hehe": "",
    "hihi": "",
    "haha": "",
    "kwkwkw": "",
}

# ─── Emoji Sentiment Markers ──────────────────────────────────────────────────
# Replace common emojis with text sentiment signals instead of stripping them.
# This preserves sentiment information for the ABSA model.

EMOJI_MAP = {
    "😍": " sangat_suka ",
    "😊": " senang ",
    "🥰": " sangat_suka ",
    "👍": " bagus ",
    "❤️": " suka ",
    "💕": " suka ",
    "✨": " bagus ",
    "🔥": " populer ",
    "😋": " enak ",
    "☕": " kopi ",
    "😢": " sedih ",
    "😞": " kecewa ",
    "👎": " buruk ",
    "😡": " marah ",
    "💸": " mahal ",
    "😱": " terkejut ",
    "🤔": " ragu ",
}

# ─── Text Cleaning Functions ───────────────────────────────────────────────────

def normalize_unicode(text: str) -> str:
    """Normalize unicode characters (handle composed/decomposed forms)."""
    return unicodedata.normalize("NFKC", text)


def replace_emojis(text: str) -> str:
    """Replace emojis with sentiment text markers before stripping."""
    for emoji, replacement in EMOJI_MAP.items():
        text = text.replace(emoji, replacement)
    # Strip any remaining unicode emoji (outside BMP)
    text = text.encode("ascii", "ignore").decode("ascii")
    return text


def normalize_slang(text: str) -> str:
    """Replace informal Indonesian words with their formal equivalents.
    
    We apply word-boundary matching to avoid replacing substrings.
    e.g. 'dr' should not replace 'drama'.
    """
    return re.sub(r"\b\w+\b", lambda match: SLANG_MAP.get(match.group().lower(), match.group()), text)


def clean_text(text: str, *, trace=None) -> str:
    """Full cleaning pipeline for a single review text.
    
    Order matters:
    1. Unicode normalization
    2. Emoji → text sentiment markers
    3. Lowercase
    4. Slang normalization
    5. Remove URLs, emails, phone numbers
    6. Remove special characters (keep Indonesian letters, numbers, spaces)
    7. Collapse whitespace
    """
    if not isinstance(text, str) or not text.strip():
        return ""

    for label, transform in (
        ("Normalisasi Unicode", normalize_unicode),
        ("Pemetaan emoji", replace_emojis),
        ("Huruf kecil", str.lower),
        ("Normalisasi ragam informal", normalize_slang),
    ):
        before = text
        text = transform(text)
        if trace is not None:
            trace.append((label, before, text))

    before = text

    # Remove URLs
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    # Remove email addresses
    text = re.sub(r"\S+@\S+\.\S+", " ", text)
    # Remove phone numbers
    text = re.sub(r"(\+62|08)\d{8,11}", " ", text)
    # Keep Indonesian letters (a-z, accented), digits, and basic punctuation
    text = re.sub(r"[^a-z0-9\s.,!?'\-]", " ", text)
    # Collapse multiple spaces/newlines
    text = re.sub(r"\s+", " ", text).strip()

    if trace is not None:
        trace.append(("Pembersihan", before, text))
    return text


MIN_REVIEW_WORDS = 5


def compute_text_stats(text: str) -> dict:
    """Compute basic statistics useful for filtering low-quality reviews."""
    words = text.split()
    return {
        "word_count": len(words),
        "char_count": len(text),
        "avg_word_len": round(sum(len(w) for w in words) / max(len(words), 1), 2),
    }

# ─── Main Pipeline ────────────────────────────────────────────────────────────

def preprocess_cafes(df_cafes: pd.DataFrame) -> pd.DataFrame:
    """Clean cafe metadata — deduplicate and fill missing coordinates."""
    log.info(f"Processing {len(df_cafes):,} cafes...")

    # Deduplicate by name (keep highest review_count if duplicated)
    df_cafes = (
        df_cafes
        .sort_values("review_count", ascending=False)
        .drop_duplicates(subset="name", keep="first")
        .reset_index(drop=True)
    )

    # Clean name and address
    df_cafes["name"] = df_cafes["name"].str.strip().str.title()
    df_cafes["address"] = df_cafes["address"].fillna("").str.strip()
    df_cafes["categories"] = df_cafes["categories"].fillna("").str.lower().str.strip()

    # Flag cafes with missing coordinates (will need geocoding)
    df_cafes["needs_geocoding"] = df_cafes["latitude"].isna() | df_cafes["longitude"].isna()
    missing_coords = df_cafes["needs_geocoding"].sum()
    if missing_coords > 0:
        log.warning(f"  {missing_coords} cafes have missing coordinates — flag 'needs_geocoding' set")

    log.info(f"  Cafes after dedup: {len(df_cafes):,}")
    return df_cafes


def preprocess_reviews(df_reviews: pd.DataFrame) -> pd.DataFrame:
    """Clean review text and compute quality metrics."""
    log.info(f"Processing {len(df_reviews):,} reviews...")

    import pandas as pd
    from tqdm import tqdm

    tqdm.pandas(desc="Cleaning review text")

    # Apply full text cleaning pipeline
    df_reviews["text_clean"] = df_reviews["text"].progress_apply(clean_text)

    # Compute text stats for quality filtering
    stats = pd.DataFrame(
        df_reviews["text_clean"].map(compute_text_stats).tolist(),
        index=df_reviews.index,
        columns=["word_count", "char_count", "avg_word_len"],
    )
    df_reviews = pd.concat([df_reviews, stats], axis=1)

    # Filter: remove reviews that are too short (< 5 words) or empty after cleaning
    before = len(df_reviews)
    df_reviews = df_reviews[df_reviews["word_count"] >= MIN_REVIEW_WORDS].reset_index(drop=True)
    log.info(f"  Removed {before - len(df_reviews):,} too-short reviews (< 5 words)")

    # Normalize rating to float
    df_reviews["rating"] = pd.to_numeric(df_reviews["rating"], errors="coerce")

    log.info(f"  Reviews after cleaning: {len(df_reviews):,}")
    if not df_reviews.empty:
        log.info(f"  Avg review length: {df_reviews['word_count'].mean():.1f} words")

    return df_reviews


def create_absa_template(df_reviews: pd.DataFrame) -> pd.DataFrame:
    """
    Create the ABSA training template CSV.

    Format expected by IndoBERT fine-tuning (train_absa.py):
        review_id, cafe_id, text_clean, aspect, sentiment, confidence

    At this stage, 'aspect' and 'sentiment' are empty — they will be filled
    either by manual labeling (data/labeled/) or by weak supervision rules.

    Common ABSA aspects for cafes (domain-specific):
        - wifi         (speed, stability)
        - harga        (price, value for money)
        - suasana      (ambience, atmosphere)
        - pelayanan    (service, staff)
        - makanan      (food quality, taste)
        - minuman/kopi (coffee quality)
        - tempat       (seating, space, capacity)
        - kebersihan   (cleanliness)
        - lokasi       (accessibility, parking)

    These aspects come from analysis of common Indonesian cafe review keywords.
    """
    df_absa = df_reviews[["review_id", "cafe_id", "text_clean", "rating"]].copy()
    df_absa["aspect"] = ""        # To be labeled
    df_absa["sentiment"] = ""     # To be labeled
    df_absa["confidence"] = None  # Model confidence (filled during inference)
    return df_absa


def run(raw_dir: Path = DATA_RAW, output_dir: Path = DATA_PROCESSED) -> None:
    import pandas as pd

    cafes_csv = raw_dir / "cafes.csv"
    reviews_csv = raw_dir / "reviews.csv"

    # ── Load raw data ──
    if not cafes_csv.is_file() or not reviews_csv.is_file():
        log.error(
            "Expected cafes.csv and reviews.csv in %s. Run the scraper or dataset loader first.", raw_dir
        )
        sys.exit(1)

    df_cafes = pd.read_csv(cafes_csv)
    df_reviews = pd.read_csv(reviews_csv)

    log.info(f"Raw data loaded: {len(df_cafes):,} cafes, {len(df_reviews):,} reviews")

    # ── Process ──
    df_cafes_clean = preprocess_cafes(df_cafes)
    df_reviews_clean = preprocess_reviews(df_reviews)

    # Only keep reviews for cafes that survived dedup
    valid_cafe_ids = set(df_cafes_clean["cafe_id"])
    df_reviews_clean = df_reviews_clean[
        df_reviews_clean["cafe_id"].isin(valid_cafe_ids)
    ].reset_index(drop=True)

    df_absa = create_absa_template(df_reviews_clean)

    # ── Save ──
    output_dir.mkdir(parents=True, exist_ok=True)
    cafes_clean = output_dir / "cafes_clean.csv"
    reviews_clean = output_dir / "reviews_clean.csv"
    absa_train = output_dir / "absa_train.csv"
    df_cafes_clean.to_csv(cafes_clean, index=False)
    df_reviews_clean.to_csv(reviews_clean, index=False)
    df_absa.to_csv(absa_train, index=False)

    log.info("\nPreprocessing complete!")
    log.info(f"  Cafes   : {len(df_cafes):,}  -> {len(df_cafes_clean):,}  -> {cafes_clean}")
    log.info(f"  Reviews : {len(df_reviews):,}  -> {len(df_reviews_clean):,}  -> {reviews_clean}")
    log.info(f"  ABSA template: {len(df_absa):,} rows  -> {absa_train}")
    log.info(
        "\nNext step: manually label a subset in data/labeled/ for ABSA training,\n"
        "or run weak supervision in train_absa.py"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Clean the raw Cafind CSV dataset.")
    parser.add_argument("--raw-dir", type=Path, default=DATA_RAW, help="Folder with cafes.csv and reviews.csv")
    parser.add_argument("--output-dir", type=Path, default=DATA_PROCESSED, help="Folder for preprocessed CSV files")
    args = parser.parse_args()
    run(args.raw_dir, args.output_dir)
