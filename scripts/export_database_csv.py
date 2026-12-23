"""Export a consistent, read-only database snapshot in the scraper CSV format."""

import argparse
import asyncio
import csv
import json
import os
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

if __package__:
    from .scraper_storage import CAFE_FIELDS, REVIEW_FIELDS, _write_rows
else:
    from scraper_storage import CAFE_FIELDS, REVIEW_FIELDS, _write_rows

ROOT = Path(__file__).resolve().parents[2]
EXPORT_LOCK = 0x4341464A


def csv_value(value):
    if value is None:
        return ""
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, uuid.UUID):
        return str(value)
    if isinstance(value, list):
        return ", ".join(value)
    return value


def prepare_rows(cafes, reviews):
    cafe_rows = [{field: csv_value(row.get(field)) for field in CAFE_FIELDS} for row in cafes]
    review_rows = [{field: csv_value(row.get(field)) for field in REVIEW_FIELDS} for row in reviews]
    cafe_ids = {row["cafe_id"] for row in cafe_rows}
    if len(cafe_ids) != len(cafe_rows):
        raise ValueError("Duplicate cafe IDs in export")
    if len({row["review_id"] for row in review_rows}) != len(review_rows):
        raise ValueError("Duplicate review IDs in export")
    if any(row["cafe_id"] not in cafe_ids for row in review_rows):
        raise ValueError("Review refers to a cafe missing from the export")
    return cafe_rows, review_rows


def write_snapshot(directory, cafes, reviews):
    """Validate both staged CSVs and back up the existing pair before publishing."""
    cafes, reviews = prepare_rows(cafes, reviews)
    directory.mkdir(parents=True, exist_ok=True)
    tables = (("cafes.csv", CAFE_FIELDS, cafes), ("reviews.csv", REVIEW_FIELDS, reviews))
    existing = {name for name, _, _ in tables if (directory / name).exists()}
    backup = None
    if existing:
        backup = directory / ".csv_backups" / f"before_db_export_{datetime.now(timezone.utc):%Y%m%dT%H%M%S}_{uuid.uuid4().hex[:8]}"
    report = {
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "cafes": len(cafes), "reviews": len(reviews),
        "backup": str(backup.resolve()) if backup else None,
        "notes": [
            "CSV IDs use database IDs, which differ from original scraper IDs.",
            "Review text uses raw_text when present, otherwise text.",
            "scraped_at uses database created_at; source_query is unavailable in the database.",
            "published_at uses the stored database date, which may be an ingestion-date fallback.",
            "Only data already stored in the database can be recovered.",
        ],
    }
    with TemporaryDirectory(dir=directory, prefix=".db_export_") as work:
        staged = Path(work)
        for name, fields, rows in tables:
            _write_rows(staged / name, fields, rows)
            with (staged / name).open(newline="", encoding="utf-8") as file:
                saved = list(csv.DictReader(file))
            expected = [{key: str(value) for key, value in row.items()} for row in rows]
            if saved != expected:
                raise RuntimeError(f"CSV verification failed: {directory / name}")

        report_name = "database_export.json"
        (staged / report_name).write_text(json.dumps(report, indent=2), encoding="utf-8")
        if backup:
            backup.mkdir(parents=True)
            for name in sorted(existing):
                shutil.copy2(directory / name, backup / name)
        replaced = []
        try:
            for name, _, _ in tables:
                os.replace(staged / name, directory / name)
                replaced.append(name)
            os.replace(staged / report_name, directory / report_name)
        except OSError:
            for name in reversed(replaced):
                if name in existing:
                    shutil.copy2(backup / name, staged / name)
                    os.replace(staged / name, directory / name)
                else:
                    (directory / name).unlink()
            raise
    return report


async def export_database(directory, *, database_url=None):
    import asyncpg

    if database_url is None:
        from dotenv import load_dotenv

        load_dotenv(ROOT / "cafind-backend" / ".env")
        database_url = os.environ.get("DATABASE_URL", "")
    if not database_url:
        raise RuntimeError("DATABASE_URL tidak tersedia; periksa backend/.env")
    url = database_url.replace("postgresql+asyncpg://", "postgresql://", 1)
    connection = await asyncpg.connect(url, timeout=15, command_timeout=30)
    try:
        # Lock before reading the snapshot so concurrent exports publish in snapshot order.
        await connection.execute("SELECT pg_advisory_lock($1::bigint)", EXPORT_LOCK)
        async with connection.transaction(isolation="repeatable_read", readonly=True):
            cafes = await connection.fetch("""
                SELECT id AS cafe_id, name, address, latitude, longitude, rating,
                       review_count, categories, phone, website, price_range, price_min,
                       price_max, opening_hours, created_at AS scraped_at
                FROM cafes ORDER BY id
            """)
            reviews = await connection.fetch("""
                SELECT id AS review_id, cafe_id, author_name, rating,
                       COALESCE(raw_text, text) AS text, published_at, likes,
                       created_at AS scraped_at
                FROM reviews ORDER BY cafe_id, id
            """)
        return write_snapshot(directory, cafes, reviews)
    finally:
        await connection.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "machine_learning" / "data" / "db_export" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S"))
    args = parser.parse_args()
    report = asyncio.run(export_database(args.output_dir))
    print(f"Export verified: {report['cafes']} cafes, {report['reviews']} reviews")
    print(f"Output: {args.output_dir.resolve()}")
    if report["backup"]:
        print(f"Previous CSV backup: {report['backup']}")


if __name__ == "__main__":
    main()
