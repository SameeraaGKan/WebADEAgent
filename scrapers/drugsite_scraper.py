from __future__ import annotations

import asyncio
import random
import time
from datetime import datetime

import requests
from bs4 import BeautifulSoup

from models.ade import RawPost
from scrapers.base import BaseScraper

USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/123.0.0.0 Safari/537.36",
    "Mozilla/5.0 (X11; Linux x86_64; rv:124.0) Gecko/20100101 Firefox/124.0",
]


def _random_ua() -> str:
    return random.choice(USER_AGENTS)


def _polite_get(url: str, delay: float = 1.5) -> requests.Response | None:
    time.sleep(delay)
    try:
        resp = requests.get(
            url,
            headers={"User-Agent": _random_ua()},
            timeout=12,
            allow_redirects=True,
        )
        if resp.status_code == 200:
            return resp
    except Exception:
        pass
    return None


class DrugsiteScraper(BaseScraper):
    """Scrapes patient reviews from Drugs.com and WebMD with polite rate-limiting."""

    async def search(self, drug: str, reaction: str | None, limit: int = 25) -> list[RawPost]:
        return await asyncio.to_thread(self._sync_search, drug, reaction, limit)

    def _sync_search(self, drug: str, reaction: str | None, limit: int) -> list[RawPost]:
        posts: list[RawPost] = []
        half = limit // 2

        posts.extend(self._scrape_drugs_com(drug, reaction, half))
        if len(posts) < limit:
            posts.extend(self._scrape_webmd(drug, reaction, limit - len(posts)))

        return posts[:limit]

    def _scrape_drugs_com(self, drug: str, reaction: str | None, limit: int) -> list[RawPost]:
        slug = drug.lower().replace(" ", "-")
        url = f"https://www.drugs.com/comments/{slug}/"
        resp = _polite_get(url)
        if not resp:
            return []

        soup = BeautifulSoup(resp.text, "lxml")
        posts: list[RawPost] = []

        for card in soup.select(".ddc-comment")[:limit]:
            text_el = card.select_one(".ddc-comment-content")
            date_el = card.select_one(".ddc-comment-date")
            author_el = card.select_one(".ddc-comment-user")

            if not text_el:
                continue

            body = text_el.get_text(separator=" ", strip=True)
            if not body:
                continue

            posted_at: datetime | None = None
            if date_el:
                try:
                    posted_at = datetime.strptime(
                        date_el.get_text(strip=True), "%B %d, %Y"
                    )
                except ValueError:
                    pass

            # filter to reaction-relevant reviews if reaction specified
            if reaction and reaction.lower() not in body.lower():
                continue

            posts.append(
                RawPost(
                    source="drugs_com",
                    url=url,
                    title=f"Drugs.com review for {drug}",
                    body=body,
                    author=author_el.get_text(strip=True) if author_el else None,
                    posted_at=posted_at,
                    drug_mentions=[drug],
                    query_drug=drug,
                    query_reaction=reaction,
                )
            )

        return posts

    def _scrape_webmd(self, drug: str, reaction: str | None, limit: int) -> list[RawPost]:
        slug = drug.lower().replace(" ", "-")
        search_url = f"https://www.webmd.com/drugs/2/search?type=drugs&query={slug}"
        resp = _polite_get(search_url, delay=2.0)
        if not resp:
            return []

        soup = BeautifulSoup(resp.text, "lxml")
        posts: list[RawPost] = []

        # WebMD drug review pages follow pattern /drugs/2/drug-XXXXX/reviews
        review_links = soup.select("a[href*='/drugs/2/drug-']")
        if not review_links:
            return []

        drug_href = review_links[0].get("href", "")
        review_url = f"https://www.webmd.com{drug_href.split('?')[0]}/reviews"

        resp2 = _polite_get(review_url, delay=2.0)
        if not resp2:
            return []

        soup2 = BeautifulSoup(resp2.text, "lxml")

        for review in soup2.select(".review-details-holder")[:limit]:
            body_el = review.select_one(".description")
            date_el = review.select_one(".date")

            if not body_el:
                continue

            body = body_el.get_text(separator=" ", strip=True)
            if not body:
                continue

            if reaction and reaction.lower() not in body.lower():
                continue

            posted_at: datetime | None = None
            if date_el:
                try:
                    posted_at = datetime.strptime(
                        date_el.get_text(strip=True), "%m/%d/%Y"
                    )
                except ValueError:
                    pass

            posts.append(
                RawPost(
                    source="webmd",
                    url=review_url,
                    title=f"WebMD review for {drug}",
                    body=body,
                    author=None,
                    posted_at=posted_at,
                    drug_mentions=[drug],
                    query_drug=drug,
                    query_reaction=reaction,
                )
            )

        return posts
