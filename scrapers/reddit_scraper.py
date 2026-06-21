from __future__ import annotations

import asyncio
import time
from datetime import datetime, timezone

import requests

from models.ade import RawPost
from scrapers.base import BaseScraper

# Reddit's public JSON search — no API key needed
REDDIT_SEARCH_URL = "https://www.reddit.com/search.json"
REDDIT_SUBREDDIT_URL = "https://www.reddit.com/r/{sub}/search.json"

PATIENT_SUBREDDITS = [
    "AskDocs",
    "pharmacy",
    "ChronicIllness",
    "diabetes",
    "diabetes_t1",
    "cancer",
    "MultipleSclerosis",
    "depression",
    "anxiety",
    "Hypothyroidism",
    "Fibromyalgia",
    "CrohnsDisease",
    "ibs",
    "medication",
]

HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; MedicalADEResearch/1.0; academic use)"
}


class RedditScraper(BaseScraper):
    """Searches Reddit via public JSON endpoints — no API key or PRAW required."""

    async def search(self, drug: str, reaction: str | None, limit: int = 25) -> list[RawPost]:
        return await asyncio.to_thread(self._sync_search, drug, reaction, limit)

    def _sync_search(self, drug: str, reaction: str | None, limit: int) -> list[RawPost]:
        query = f"{drug} {reaction}" if reaction else drug
        posts: list[RawPost] = []
        seen: set[str] = set()

        # 1. Site-wide Reddit search
        posts.extend(self._search_global(query, drug, reaction, limit, seen))

        # 2. Per-subreddit search for highest-signal subs
        if len(posts) < limit:
            for sub in PATIENT_SUBREDDITS[:5]:
                if len(posts) >= limit:
                    break
                posts.extend(
                    self._search_subreddit(sub, query, drug, reaction, 5, seen)
                )
                time.sleep(1)  # polite rate limit

        return posts[:limit]

    def _search_global(
        self,
        query: str,
        drug: str,
        reaction: str | None,
        limit: int,
        seen: set[str],
    ) -> list[RawPost]:
        params = {
            "q": query,
            "sort": "new",
            "t": "year",
            "limit": min(limit, 25),
            "type": "link",
        }
        return self._fetch_and_parse(
            REDDIT_SEARCH_URL, params, drug, reaction, seen
        )

    def _search_subreddit(
        self,
        sub: str,
        query: str,
        drug: str,
        reaction: str | None,
        limit: int,
        seen: set[str],
    ) -> list[RawPost]:
        params = {
            "q": query,
            "sort": "new",
            "t": "year",
            "limit": limit,
            "restrict_sr": "true",
        }
        url = REDDIT_SUBREDDIT_URL.format(sub=sub)
        return self._fetch_and_parse(url, params, drug, reaction, seen)

    def _fetch_and_parse(
        self,
        url: str,
        params: dict,
        drug: str,
        reaction: str | None,
        seen: set[str],
    ) -> list[RawPost]:
        try:
            resp = requests.get(url, params=params, headers=HEADERS, timeout=12)
            if resp.status_code != 200:
                return []
            data = resp.json()
        except Exception:
            return []

        posts: list[RawPost] = []
        for child in data.get("data", {}).get("children", []):
            d = child.get("data", {})
            permalink = d.get("permalink", "")
            post_url = f"https://www.reddit.com{permalink}"

            if not permalink or post_url in seen:
                continue
            seen.add(post_url)

            title = d.get("title", "")
            selftext = d.get("selftext", "")
            body = f"{title}\n\n{selftext}".strip()
            if not body:
                continue

            created = d.get("created_utc")
            posted_at: datetime | None = None
            if created:
                posted_at = datetime.fromtimestamp(created, tz=timezone.utc).replace(tzinfo=None)

            posts.append(
                RawPost(
                    source="reddit",
                    url=post_url,
                    title=title,
                    body=body,
                    author=d.get("author"),
                    posted_at=posted_at,
                    drug_mentions=[drug],
                    query_drug=drug,
                    query_reaction=reaction,
                )
            )

        return posts
