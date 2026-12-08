"""Unit tests for GDELT and YouTube ingestion connectors."""

import unittest
from datetime import datetime
from unittest.mock import patch

from ingestion.common import extract_article_body_from_html
from ingestion.gdelt_api import gdelt_articles_to_entries, parse_gdelt_date
from ingestion.reddit import parse_reddit_timestamp, reddit_posts_to_entries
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

    def test_extract_article_body_from_html(self):
        html_doc = """
        <html><body>
          <nav>Menu item that should be removed</nav>
          <article>
            <p>आरबीआई ने आज मौद्रिक नीति समिति की बैठक में रेपो दर को 6.5 प्रतिशत पर स्थिर रखने का निर्णय लिया।</p>
            <p>इस फैसले से बैंकिंग सेक्टर और आम कर्जदारों को बड़ी राहत मिली है और बाजार में सकारात्मक रुख है।</p>
          </article>
          <script>var bad = 1;</script>
        </body></html>
        """
        body = extract_article_body_from_html(html_doc, min_length=50)
        self.assertIn("आरबीआई ने आज मौद्रिक नीति", body)
        self.assertNotIn("Menu item", body)
        self.assertNotIn("var bad", body)

    def test_gdelt_articles_with_full_text(self):
        articles = [
            {
                "title": "आरबीआई नीति",
                "url": "https://www.bbc.com/hindi/articles/1",
                "seendate": "20261125T143000Z",
            }
        ]
        with patch("ingestion.gdelt_api.fetch_article_text", return_value="विस्तृत समाचार पाठ यहाँ है।"):
            entries = gdelt_articles_to_entries(articles, fetch_full_text=True)
        self.assertIn("विस्तृत समाचार पाठ यहाँ है।", entries[0]["raw_text"])

    def test_reddit_connector_normalization(self):
        ts = parse_reddit_timestamp(1764072000)
        self.assertIsNotNone(ts)
        children = [
            {
                "data": {
                    "title": "निफ्टी और बैंकिंग शेयरों पर चर्चा",
                    "permalink": "/r/IndianStockMarket/comments/abc/test/",
                    "selftext": "आज आरबीआई के फैसले का बाजार पर क्या असर होगा?",
                    "created_utc": 1764072000,
                }
            },
            {"data": {"title": "", "permalink": ""}},
        ]
        entries = reddit_posts_to_entries(children)
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["link"], "https://www.reddit.com/r/IndianStockMarket/comments/abc/test/")
        self.assertIn("आरबीआई के फैसले", entries[0]["raw_text"])


if __name__ == "__main__":
    unittest.main()
