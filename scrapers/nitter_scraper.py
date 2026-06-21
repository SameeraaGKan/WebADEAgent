from __future__ import annotations

import asyncio
import time
import urllib.parse
from datetime import datetime

import requests
from bs4 import BeautifulSoup

from models.ade import RawPost
from scrapers.base import BaseScraper

# Public Nitter instances — tried in order until one responds
NITTER_INSTANCES = [
    "https://nitter.privacydev.net",
    "https://nitter.poast.org",
    "https://nitter.cz",
]


class NitterScraper(BaseScraper):
    """Scrapes Twitter/X posts via public Nitter instances (no API key required)."""

    async def search(self, drug: str, reaction: str | None, limit: int = 25) -> list[RawPost]:
        return await asyncio.to_thread(self._sync_search, drug, reaction, limit)

    def _sync_search(self, drug: str, reaction: str | None, limit: int) -> list[RawPost]:
        query = f"{drug} adverse reaction"
        if reaction:
            query = f"{drug} {reaction}"

        encoded = urllib.parse.quote(query)

        for instance in NITTER_INSTANCES:
            url = f"{instance}/search?q={encoded}&f=tweets"
            posts = self._scrape_instance(url, drug, reaction, limit)
            if posts:
                return posts
            time.sleep(1)

        return []

    def _scrape_instance(
        self, url: str, drug: str, reaction: str | None, limit: int
    ) -> list[RawPost]:
        try:
            resp = requests.get(
                url,
                headers={"User-Agent": "Mozilla/5.0"},
                timeout=10,
            )
            if resp.status_code != 200:
                return []
        except Exception:
            return []

        soup = BeautifulSoup(resp.text, "lxml")
        posts: list[RawPost] = []

        for tweet in soup.select(".timeline-item")[:limit]:
            content_el = tweet.select_one(".tweet-content")
            date_el = tweet.select_one(".tweet-date a")
            author_el = tweet.select_one(".username")

            if not content_el:
                continue

            body = content_el.get_text(separator=" ", strip=True)
            if not body:
                continue

            tweet_url = ""
            if date_el and date_el.get("href"):
                instance_base = url.split("/search")[0]
                tweet_url = instance_base + date_el["href"]

            posted_at: datetime | None = None
            if date_el and date_el.get("title"):
                try:
                    posted_at = datetime.strptime(
                        date_el["title"], "%b %d, %Y · %I:%M %p UTC"
                    )
                except ValueError:
                    pass

            posts.append(
                RawPost(
                    source="nitter",
                    url=tweet_url or url,
                    title=None,
                    body=body,
                    author=author_el.get_text(strip=True) if author_el else None,
                    posted_at=posted_at,
                    drug_mentions=[drug],
                    query_drug=drug,
                    query_reaction=reaction,
                )
            )

        return posts
