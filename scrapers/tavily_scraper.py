from __future__ import annotations

import os

from models.ade import RawPost
from scrapers.base import BaseScraper


class TavilyScraper(BaseScraper):
    """Broad web search via Tavily API — finds forum posts, news, blogs."""

    def __init__(self) -> None:
        from tavily import TavilyClient

        api_key = os.environ.get("TAVILY_API_KEY", "")
        self._client = TavilyClient(api_key=api_key)

    async def search(self, drug: str, reaction: str | None, limit: int = 25) -> list[RawPost]:
        import asyncio

        queries = self._build_queries(drug, reaction)
        posts: list[RawPost] = []
        seen: set[str] = set()
        per_query = max(5, limit // len(queries))

        for query in queries:
            try:
                results = await asyncio.to_thread(
                    self._client.search,
                    query,
                    max_results=per_query,
                    search_depth="advanced",
                    include_raw_content=False,
                )
            except Exception:
                continue

            for r in results.get("results", []):
                url = r.get("url", "")
                if not url or url in seen:
                    continue
                seen.add(url)

                posts.append(
                    RawPost(
                        source="tavily",
                        url=url,
                        title=r.get("title"),
                        body=r.get("content", ""),
                        author=None,
                        posted_at=None,
                        drug_mentions=[drug],
                        query_drug=drug,
                        query_reaction=reaction,
                    )
                )
                if len(posts) >= limit:
                    return posts

        return posts

    @staticmethod
    def _build_queries(drug: str, reaction: str | None) -> list[str]:
        base = f'"{drug}"'
        queries = [
            f'{base} "adverse reaction" patient experience',
            f'{base} "side effect" "I experienced" OR "I had" OR "after taking"',
        ]
        if reaction:
            queries.insert(0, f'{base} "{reaction}"')
        return queries
