from __future__ import annotations

import json
import os
from datetime import datetime

import anthropic

from models.ade import ADERecord, RawPost

_SYSTEM = """You are a pharmacovigilance expert. Your job is to analyse internet posts and determine whether they describe a real adverse drug event (ADE) — i.e., a harmful or unintended reaction to a medication reported by a patient, caregiver, or witness.

Criteria for a positive ADE classification:
- The post describes a first-person experience OR a witnessed experience
- A specific drug or medication is mentioned (brand or generic)
- An unintended, harmful, or unexpected reaction is described
- The reaction plausibly occurred after taking the drug

NOT an ADE:
- General questions ("can ibuprofen cause X?")
- Scientific/academic discussion with no personal experience
- News articles without a patient account
- Speculation or hypothetical statements

Return ONLY valid JSON with no markdown, matching this schema:
{
  "is_ade": true/false,
  "confidence": 0.0 to 1.0,
  "drug_name": "exact drug name mentioned, or query drug if not explicit",
  "adverse_event": "brief description of the reaction",
  "severity": "mild" | "moderate" | "severe" | "unknown",
  "patient_age": "age as string or null",
  "patient_sex": "male" | "female" | "other" | null,
  "outcome": "recovered" | "hospitalized" | "death" | "ongoing" | "unknown",
  "verbatim_excerpt": "the most relevant 1-3 sentences from the post"
}

If is_ade is false, still return valid JSON but set confidence low and leave other fields as reasonable defaults."""

_CLIENT: anthropic.Anthropic | None = None


def _get_client() -> anthropic.Anthropic:
    global _CLIENT
    if _CLIENT is None:
        _CLIENT = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY", ""))
    return _CLIENT


class ADEClassifier:
    """Classifies raw posts as ADE reports using Claude and extracts structured fields."""

    MODEL = "claude-sonnet-4-6"

    def classify(self, post: RawPost) -> ADERecord:
        content = self._build_content(post)
        client = _get_client()

        message = client.messages.create(
            model=self.MODEL,
            max_tokens=512,
            system=_SYSTEM,
            messages=[{"role": "user", "content": content}],
        )

        raw_json = message.content[0].text.strip()

        # Strip markdown code fences if model wraps response despite instructions
        if raw_json.startswith("```"):
            raw_json = raw_json.split("```")[1]
            if raw_json.startswith("json"):
                raw_json = raw_json[4:]
        raw_json = raw_json.strip()

        data = json.loads(raw_json)

        return ADERecord.from_raw(
            post,
            is_ade=bool(data.get("is_ade", False)),
            confidence=float(data.get("confidence", 0.0)),
            drug_name=data.get("drug_name") or post.query_drug,
            adverse_event=data.get("adverse_event", "unknown"),
            severity=data.get("severity", "unknown"),
            patient_age=data.get("patient_age"),
            patient_sex=data.get("patient_sex"),
            outcome=data.get("outcome", "unknown"),
            verbatim_excerpt=data.get("verbatim_excerpt", post.body[:300]),
        )

    def classify_batch(self, posts: list[RawPost]) -> list[ADERecord]:
        results = []
        for post in posts:
            try:
                results.append(self.classify(post))
            except Exception as e:
                # On failure, produce a minimal non-ADE record so we don't lose the URL
                results.append(
                    ADERecord.from_raw(
                        post,
                        is_ade=False,
                        confidence=0.0,
                        drug_name=post.query_drug,
                        adverse_event="classification failed",
                        severity="unknown",
                        outcome="unknown",
                        verbatim_excerpt=post.body[:200],
                    )
                )
        return results

    @staticmethod
    def _build_content(post: RawPost) -> str:
        parts = [f"Source: {post.source}", f"URL: {post.url}"]
        if post.title:
            parts.append(f"Title: {post.title}")
        if post.posted_at:
            parts.append(f"Posted: {post.posted_at.date()}")
        parts.append(f"\nPost text:\n{post.body[:2000]}")
        parts.append(f"\n\nContext: we are searching for adverse events related to the drug '{post.query_drug}'")
        if post.query_reaction:
            parts.append(f"and specifically the reaction '{post.query_reaction}'.")
        return "\n".join(parts)
