from __future__ import annotations

import asyncio
from datetime import datetime

import httpx

from models.ade import RawPost
from scrapers.base import BaseScraper

OPENFDA_BASE = "https://api.fda.gov/drug/event.json"


class OpenFDAScraper(BaseScraper):
    """Pulls structured adverse event reports from the FDA FAERS database (no auth required)."""

    async def search(self, drug: str, reaction: str | None, limit: int = 25) -> list[RawPost]:
        query_parts = [f'patient.drug.medicinalproduct:"{drug}"']
        if reaction:
            query_parts.append(f'patient.reaction.reactionmeddrapt:"{reaction}"')

        params = {
            "search": " AND ".join(query_parts),
            "limit": min(limit, 100),
        }

        async with httpx.AsyncClient(timeout=15) as client:
            try:
                resp = await client.get(OPENFDA_BASE, params=params)
                resp.raise_for_status()
                data = resp.json()
            except Exception:
                return []

        results = data.get("results", [])
        posts: list[RawPost] = []

        for r in results:
            reactions = [
                rx.get("reactionmeddrapt", "")
                for rx in r.get("patient", {}).get("reaction", [])
            ]
            drugs = [
                d.get("medicinalproduct", "")
                for d in r.get("patient", {}).get("drug", [])
            ]

            patient = r.get("patient", {})
            age = patient.get("patientonsetage")
            sex_code = patient.get("patientsex")
            sex = {"1": "male", "2": "female"}.get(str(sex_code))

            body_parts = [
                f"Reported reactions: {', '.join(reactions)}",
                f"Drugs involved: {', '.join(d for d in drugs if d)}",
            ]
            if age:
                body_parts.append(f"Patient age: {age}")
            if sex:
                body_parts.append(f"Patient sex: {sex}")

            report_id = r.get("safetyreportid", "unknown")
            receive_date = r.get("receivedate")
            posted_at: datetime | None = None
            if receive_date:
                try:
                    posted_at = datetime.strptime(receive_date, "%Y%m%d")
                except ValueError:
                    pass

            posts.append(
                RawPost(
                    source="openfda",
                    url=f"https://api.fda.gov/drug/event.json?search=safetyreportid:{report_id}",
                    title=f"FDA FAERS Report #{report_id}",
                    body="\n".join(body_parts),
                    author=None,
                    posted_at=posted_at,
                    drug_mentions=drugs,
                    query_drug=drug,
                    query_reaction=reaction,
                )
            )

        return posts
