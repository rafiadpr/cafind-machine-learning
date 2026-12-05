import csv
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from scripts import scraper


class RecoveryTests(unittest.IsolatedAsyncioTestCase):
    async def test_bad_cafe_does_not_stop_the_next_cafe(self):
        page = SimpleNamespace(wait_for_timeout=AsyncMock())
        context = SimpleNamespace(pages=[page], close=AsyncMock())
        cafe = dict.fromkeys(scraper.CAFE_FIELDS, "")
        cafe.update(cafe_id="ok", name="Good Cafe", latitude=-7.9, longitude=112.6, rating=4)
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(scraper, "async_playwright"),
            patch.object(scraper, "launch_browser", AsyncMock(return_value=context)),
            patch.object(scraper.asyncio, "sleep", AsyncMock()),
            patch.object(scraper, "search_cafes", AsyncMock()),
            patch.object(scraper, "scroll_results_panel", AsyncMock()),
            patch.object(scraper, "collect_cafe_links", AsyncMock(return_value=["bad", "good"])),
            patch.object(scraper, "scrape_cafe_details", AsyncMock(side_effect=[None, cafe])) as details,
            patch.object(scraper, "scrape_reviews", AsyncMock(return_value=[])),
        ):
            await scraper.run_scraper(["cafe"], 2, output_dir=Path(directory), no_backend=True)
            with (Path(directory) / "cafes.csv").open(encoding="utf-8", newline="") as handle:
                self.assertEqual([row["cafe_id"] for row in csv.DictReader(handle)], ["ok"])
        self.assertEqual([call.args[1] for call in details.await_args_list], ["bad", "good"])
        context.close.assert_awaited_once()
