from __future__ import annotations

from abc import ABC, abstractmethod

from models.ade import RawPost


class BaseScraper(ABC):
    @abstractmethod
    async def search(
        self,
        drug: str,
        reaction: str | None,
        limit: int = 25,
    ) -> list[RawPost]:
        """Search for posts mentioning drug and/or reaction. Returns raw posts."""
        ...
