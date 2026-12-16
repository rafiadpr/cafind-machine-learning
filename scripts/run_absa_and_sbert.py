
"""ABSA/SBERT database pipeline with an optional local JSON preview."""
import argparse
import asyncio
import logging
import os
import sys
import json
from pathlib import Path
from typing import Any, Dict, List

ML_DIR = Path(__file__).resolve().parents[1]
BACKEND_DIR = Path(os.environ.get('CAFIND_BACKEND_DIR', str(ML_DIR.parent / 'cafind-backend'))).resolve()
sys.path.insert(0, str(BACKEND_DIR))
sys.path.insert(0, str(ML_DIR))
logger = logging.getLogger('cafind.runner')


def get_async_engine():
    """Initializes SQLAlchemy async engine using DATABASE_URL."""
    from sqlalchemy.ext.asyncio import create_async_engine

    db_url = os.environ['DATABASE_URL']
    if not db_url.startswith("postgresql+asyncpg://"):
        db_url = db_url.replace("postgresql://", "postgresql+asyncpg://")
    return create_async_engine(db_url, echo=False)


async def run_pipeline(batch_size: int = 100, test_query: str = "tempat nongkrong estetik kopi enak colokan banyak"):
    from dotenv import load_dotenv

    load_dotenv(BACKEND_DIR / '.env')
    from sqlalchemy import func, select
    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
    from app.db.models import AspectSentiment, Cafe, Review
    from src.absa_pipeline import process_reviews_and_save_to_db
    from src.sbert_embedder import SemanticVibeEngine

    logger.info("================================================================")
    logger.info("Starting Cafind Offline ABSA and SBERT Indexing Pipeline")
    logger.info("================================================================")

    engine = get_async_engine()
    try:
        session_factory = async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)

        # ── STEP 1: Run ABSA on Unprocessed Reviews ──────────────────────────────
        logger.info("\n--- STEP 1: Aspect-Based Sentiment Analysis (ABSA) ---")
        async with session_factory() as session:
            absa_stats = await process_reviews_and_save_to_db(session, batch_size=batch_size)
            logger.info(f"ABSA Stats: {absa_stats}")

            # Total aspect sentiments in DB
            total_as = await session.scalar(select(func.count(AspectSentiment.id)))
            logger.info(f"Total AspectSentiment rows currently in DB: {total_as}")

        # ── STEP 2: Aggregate Cafe Corpora for SBERT ──────────────────────────────
        logger.info("\n--- STEP 2: Aggregating Cafe Documents & Reviews ---")
        async with session_factory() as session:
            # Load all cafes
            cafes_stmt = select(Cafe).order_by(Cafe.name.asc())
            cafes = (await session.execute(cafes_stmt)).scalars().all()
            logger.info(f"Found {len(cafes)} cafes in database.")

            cafe_documents: List[Dict[str, Any]] = []

            for cafe in cafes:
                # Load cafe reviews
                rev_stmt = (
                    select(Review.text, Review.rating, Review.likes)
                    .where(Review.cafe_id == cafe.id)
                    .order_by(Review.rating.desc(), Review.likes.desc())
                    .limit(25)
                )
                rev_rows = (await session.execute(rev_stmt)).all()
                reviews_list = [{"text": r.text, "rating": r.rating, "likes": r.likes} for r in rev_rows]

                # Load dominant ABSA summary per aspect
                as_stmt = (
                    select(
                        AspectSentiment.aspect,
                        AspectSentiment.sentiment,
                        func.count().label("cnt")
                    )
                    .where(AspectSentiment.cafe_id == cafe.id)
                    .group_by(AspectSentiment.aspect, AspectSentiment.sentiment)
                    .order_by(AspectSentiment.aspect, func.count().desc())
                )
                as_rows = (await session.execute(as_stmt)).all()

                absa_profile: Dict[str, str] = {}
                seen_aspects = set()
                for row in as_rows:
                    aspect_name = row.aspect.value if hasattr(row.aspect, "value") else str(row.aspect)
                    sentiment_name = row.sentiment.value if hasattr(row.sentiment, "value") else str(row.sentiment)
                    if aspect_name not in seen_aspects:
                        seen_aspects.add(aspect_name)
                        absa_profile[aspect_name] = sentiment_name

                # Build aggregated document text
                doc_text = SemanticVibeEngine.construct_cafe_document(
                    cafe={
                        "name": cafe.name,
                        "address": cafe.address,
                        "categories": cafe.categories,
                    },
                    reviews=reviews_list,
                    absa_summary=absa_profile
                )

                cafe_documents.append({
                    "cafe_id": str(cafe.id),
                    "name": cafe.name,
                    "address": cafe.address,
                    "rating": float(cafe.rating),
                    "review_count": int(cafe.review_count),
                    "categories": list(cafe.categories),
                    "absa_profile": absa_profile,
                    "sample_reviews": [r["text"] for r in reviews_list[:5]],
                    "document_text": doc_text
                })

        # ── STEP 3: Generate SBERT Embeddings & Save Matrix Index ────────────────
        logger.info("\n--- STEP 3: Encoding with SBERT & Building Vector Index ---")
        vibe_engine = SemanticVibeEngine()
        vibe_engine.build_and_save_index(cafe_documents)

        # ── STEP 4: Verification Search Queries ──────────────────────────────────
        logger.info("\n--- STEP 4: Verification Search Queries ---")
        logger.info(f"Query 1: '{test_query}' (Unfiltered)")
        results1 = vibe_engine.search_vibe(test_query, limit=5)

        print("\n" + "=" * 80)
        print(f"SEARCH RESULTS FOR: \"{test_query}\"")
        print("=" * 80)
        for i, r in enumerate(results1, 1):
            print(f"{i}. {r['name']} (Similarity: {r['similarity_score']:.4f}, Rating: {r['rating']} stars)")
            print(f"   Address: {r['address']}")
            print(f"   ABSA Profile: {r['absa_profile']}")
            if r['highlights']:
                print(f"   Highlight: \"{r['highlights'][0]}\"")
            print("-" * 80)

        # Filtered query
        test_query_2 = "kafe murah meriah nugas sampai malam"
        filters_2 = {"facility": "positive"}
        logger.info(f"\nQuery 2: '{test_query_2}' with aspect_filter={filters_2}")
        results2 = vibe_engine.search_vibe(test_query_2, aspect_filters=filters_2, limit=5)

        print("\n" + "=" * 80)
        print(f"FILTERED SEARCH RESULTS FOR: \"{test_query_2}\" [facility=positive]")
        print("=" * 80)
        for i, r in enumerate(results2, 1):
            print(f"{i}. {r['name']} (Final Score: {r['final_score']:.4f}, Sim: {r['similarity_score']:.4f})")
            print(f"   ABSA Profile: {r['absa_profile']}")
            if r['highlights']:
                print(f"   Highlight: \"{r['highlights'][0]}\"")
            print("-" * 80)

    finally:
        await engine.dispose()
    logger.info("\nPipeline execution finished successfully!")



def load_cafes(path):
    cafes = json.loads(Path(path).read_text(encoding='utf-8'))
    if not isinstance(cafes, list) or not cafes:
        raise ValueError('Input must contain a non-empty list of cafes')
    for cafe in cafes:
        if not isinstance(cafe, dict) or not cafe.get('cafe_id') or not cafe.get('name'):
            raise ValueError('Every cafe needs cafe_id and name')
        if not isinstance(cafe.get('reviews', []), list) or any(not isinstance(review, str) for review in cafe.get('reviews', [])):
            raise ValueError('Cafe reviews must be a list of text strings')
    return cafes

def run_preview(cafes, query, index_dir, aspect=None, sentiment='positive', limit=5):
    from collections import Counter
    from src.absa_pipeline import ABSAPipeline
    from src.sbert_embedder import SemanticVibeEngine
    pipeline = ABSAPipeline()
    documents = []
    for cafe in cafes:
        votes = {}
        for review in cafe.get('reviews', []):
            for result in pipeline.extract_aspects(review):
                votes.setdefault(result.aspect, Counter())[result.sentiment] += 1
        profile = {aspect: counts.most_common(1)[0][0] for aspect, counts in votes.items()}
        reviews = [{'text': text} for text in cafe.get('reviews', [])]
        documents.append(dict(cafe, absa_profile=profile,
                              document_text=SemanticVibeEngine.construct_cafe_document(cafe, reviews, profile)))
    engine = SemanticVibeEngine(Path(index_dir) / 'cafe_embeddings.npy', Path(index_dir) / 'cafe_id_map.json')
    engine.build_and_save_index(documents)
    filters = {aspect: sentiment} if aspect else None
    return engine.search_vibe(query, aspect_filters=filters, limit=limit)

def main():
    parser = argparse.ArgumentParser(description='Cafind ABSA/SBERT database pipeline or local JSON preview')
    parser.add_argument('--input', help='Optional JSON list of cafes; omit to process the backend database')
    parser.add_argument('--batch-size', type=int, default=100)

    parser.add_argument('--query', required=True)
    parser.add_argument('--index-dir', type=Path, default=ML_DIR / 'data/processed')
    parser.add_argument('--aspect', choices=['ambience', 'facility', 'price', 'food_beverage'])
    parser.add_argument('--sentiment', choices=['positive', 'negative', 'neutral'], default='positive')
    parser.add_argument('--limit', type=int, default=5)

    args = parser.parse_args()
    if not 1 <= args.batch_size <= 1000:
        parser.error('Batch size must be between 1 and 1000.')
    if args.input:
        cafes = load_cafes(args.input)
        print(json.dumps(run_preview(cafes, args.query, args.index_dir, args.aspect, args.sentiment, args.limit), ensure_ascii=False, indent=2))
    else:
        logging.basicConfig(level=logging.INFO, stream=sys.stdout)
        asyncio.run(run_pipeline(batch_size=args.batch_size, test_query=args.query))

if __name__ == '__main__':
    main()
