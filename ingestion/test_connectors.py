"""Unit tests for GDELT and YouTube ingestion connectors."""

import unittest
from datetime import datetime

from ingestion.gdelt_api import gdelt_articles_to_entries, parse_gdelt_date
from ingestion.youtube_rss import build_youtube_raw_text, extract_video_id


class TestMultiFormatConnectors(unittest.TestCase):
    def test_parse_gdelt_date(self):
        self.assertEqual(parse_gdelt_date("20261125T143000Z"), datetime(2026, 11, 25, 14, 30, 0))
        self.assertIsNone(parse_gdelt_date("bad-date"))
        self.assertIsNone(parse_gdelt_date(None))

    def test_gdelt_articles_to_entries(self):
        articles = [
            {
                "title": "आरबीआई ने रेपो दर पर फैसला लिया",
                "url": "https://www.bbc.com/hindi/articles/1",
                "seendate": "20261125T143000Z",
            },
            {"title": "", "url": "https://example.com"},
        ]
        entries = gdelt_articles_to_entries(articles)
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["raw_text"], "आरबीआई ने रेपो दर पर फैसला लिया")
        self.assertEqual(entries[0]["published_at"], datetime(2026, 11, 25, 14, 30, 0))

    def test_extract_video_id(self):
        self.assertEqual(extract_video_id({"yt_videoid": "abc123"}), "abc123")
        self.assertEqual(
            extract_video_id({"link": "https://www.youtube.com/watch?v=xyz789&feature=share"}),
            "xyz789",
        )
        self.assertIsNone(extract_video_id({}))

    def test_build_youtube_raw_text(self):
        txt = build_youtube_raw_text(
            {"title": "बाजार समाचार", "summary": "आज निफ्टी में तेजी"},
            transcript="नमस्कार, आज बाजार में उछाल रहा।",
        )
        self.assertIn("बाजार समाचार", txt)
        self.assertIn("आज निफ्टी में तेजी", txt)
        self.assertIn("नमस्कार, आज बाजार में उछाल रहा।", txt)


if __name__ == "__main__":
    unittest.main()
