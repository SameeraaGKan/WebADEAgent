from __future__ import annotations

import asyncio
import json
import os
import uuid
from collections.abc import Callable
from datetime import datetime

from groq import Groq
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn

from extractor.classifier import ADEClassifier
from models.ade import RawPost, RunSummary
from scrapers.drugsite_scraper import DrugsiteScraper
from scrapers.nitter_scraper import NitterScraper
from scrapers.openfda_scraper import OpenFDAScraper
from scrapers.reddit_scraper import RedditScraper
from scrapers.tavily_scraper import TavilyScraper
from storage.db import Database

console = Console()

_SYSTEM = """You are a senior pharmacovigilance analyst. Your task is to find patient-reported adverse drug events (ADEs) on the internet.

You have access to tools that search different data sources. Your strategy:
1. Use ALL available search tools — each source surfaces different posts
2. Vary your search queries: try the drug name alone, drug + reaction, common misspellings or brand/generic names
3. After searching, call classify_posts with the results to extract structured ADE data
4. When all sources are exhausted, call finish_search with a brief summary

Be thorough. Use each search tool at least once."""

_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_web",
            "description": "Search the broad web for patient posts, forums, news, and blogs mentioning the drug and reaction.",
            "parameters": {
                "type": "object",
                "properties": {
                    "drug": {"type": "string", "description": "Drug name to search for"},
                    "reaction": {"type": "string", "description": "Adverse reaction or side effect (optional)"},
                    "limit": {"type": "integer", "default": 20},
                },
                "required": ["drug"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_reddit",
            "description": "Search patient-focused subreddits for first-person drug reaction reports.",
            "parameters": {
                "type": "object",
                "properties": {
                    "drug": {"type": "string"},
                    "reaction": {"type": "string"},
                    "limit": {"type": "integer", "default": 25},
                },
                "required": ["drug"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_drug_reviews",
            "description": "Scrape patient reviews from Drugs.com and WebMD for a given drug.",
            "parameters": {
                "type": "object",
                "properties": {
                    "drug": {"type": "string"},
                    "reaction": {"type": "string"},
                    "limit": {"type": "integer", "default": 20},
                },
                "required": ["drug"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_twitter",
            "description": "Search Twitter/X posts via Nitter (no API key required) for patient reports.",
            "parameters": {
                "type": "object",
                "properties": {
                    "drug": {"type": "string"},
                    "reaction": {"type": "string"},
                    "limit": {"type": "integer", "default": 20},
                },
                "required": ["drug"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_openfda",
            "description": "Query the FDA FAERS adverse event database for formal ADE reports (structured baseline).",
            "parameters": {
                "type": "object",
                "properties": {
                    "drug": {"type": "string"},
                    "reaction": {"type": "string"},
                    "limit": {"type": "integer", "default": 50},
                },
                "required": ["drug"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "classify_posts",
            "description": "Classify a batch of raw posts as ADE reports and extract structured fields. Call this after each search batch.",
            "parameters": {
                "type": "object",
                "properties": {
                    "post_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of post IDs returned by search tools to classify",
                    }
                },
                "required": ["post_ids"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish_search",
            "description": "Signal that the search is complete and provide a summary of findings.",
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {"type": "string", "description": "Brief narrative summary of what was found"},
                },
                "required": ["summary"],
            },
        },
    },
]


class Orchestrator:
    def __init__(self, db: Database) -> None:
        self._db = db
        self._client = Groq(api_key=os.environ.get("GROQ_API_KEY", ""))
        self._classifier = ADEClassifier()
        self._scrapers = {
            "web": TavilyScraper(),
            "reddit": RedditScraper(),
            "drug_reviews": DrugsiteScraper(),
            "twitter": NitterScraper(),
            "openfda": OpenFDAScraper(),
        }
        self._staged: dict[str, RawPost] = {}
        self._run: RunSummary | None = None
        self._agent_summary: str = ""
        self._on_tool_call: Callable[[str, dict, dict], None] | None = None

    async def run(
        self,
        drug: str,
        reaction: str | None,
        limit: int = 50,
        since: datetime | None = None,
        on_tool_call: Callable[[str, dict, dict], None] | None = None,
    ) -> RunSummary:
        self._on_tool_call = on_tool_call
        run_id = str(uuid.uuid4())[:8]
        self._run = RunSummary(
            run_id=run_id,
            drug=drug,
            reaction=reaction,
            started_at=datetime.utcnow(),
        )
        self._db.start_run(self._run)

        user_msg = f"Find all patient-reported adverse drug events for the drug '{drug}'"
        if reaction:
            user_msg += f" with a focus on the reaction '{reaction}'"
        if since:
            user_msg += f". Prioritise posts from {since.date()} onward"
        user_msg += f". Use all available search tools. Limit each search to {limit // 5} results."

        messages: list[dict] = [
            {"role": "system", "content": _SYSTEM},
            {"role": "user", "content": user_msg},
        ]
        done = False

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
            transient=True,
        ) as progress:
            task = progress.add_task("Agent thinking...", total=None)

            while not done:
                response = self._client.chat.completions.create(
                    model="llama-3.3-70b-versatile",
                    max_tokens=4096,
                    tools=_TOOLS,
                    tool_choice="auto",
                    messages=messages,
                )

                choice = response.choices[0]
                msg = choice.message

                # Append assistant turn (must include tool_calls if present)
                assistant_turn: dict = {"role": "assistant", "content": msg.content or ""}
                if msg.tool_calls:
                    assistant_turn["tool_calls"] = [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                        }
                        for tc in msg.tool_calls
                    ]
                messages.append(assistant_turn)

                if choice.finish_reason == "stop" or not msg.tool_calls:
                    done = True
                    break

                for tc in msg.tool_calls:
                    tool_name = tc.function.name
                    tool_input = json.loads(tc.function.arguments)
                    progress.update(task, description=f"[cyan]{tool_name}[/cyan]({tool_input.get('drug', '')})")

                    result = await self._dispatch_tool(tool_name, tool_input)

                    if self._on_tool_call:
                        self._on_tool_call(tool_name, dict(tool_input), result)

                    if tool_name == "finish_search":
                        self._agent_summary = tool_input.get("summary", "")
                        done = True

                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": json.dumps(result),
                    })

        self._run.finished_at = datetime.utcnow()
        self._db.finish_run(self._run)
        return self._run

    async def _dispatch_tool(self, name: str, inputs: dict) -> dict:
        drug = inputs.get("drug", "")
        reaction = inputs.get("reaction") or None
        limit = int(inputs.get("limit", 20))

        if name == "search_web":
            posts = await self._scrapers["web"].search(drug, reaction, limit)
            return self._stage_posts(posts)

        elif name == "search_reddit":
            posts = await self._scrapers["reddit"].search(drug, reaction, limit)
            return self._stage_posts(posts)

        elif name == "search_drug_reviews":
            posts = await self._scrapers["drug_reviews"].search(drug, reaction, limit)
            return self._stage_posts(posts)

        elif name == "search_twitter":
            posts = await self._scrapers["twitter"].search(drug, reaction, limit)
            return self._stage_posts(posts)

        elif name == "search_openfda":
            posts = await self._scrapers["openfda"].search(drug, reaction, limit)
            return self._stage_posts(posts)

        elif name == "classify_posts":
            return await self._classify_staged(inputs.get("post_ids", []))

        elif name == "finish_search":
            return {"status": "done"}

        return {"error": f"Unknown tool: {name}"}

    def _stage_posts(self, posts: list[RawPost]) -> dict:
        ids = []
        for post in posts:
            if not self._db.url_exists(post.url):
                self._staged[post.id] = post
                ids.append(post.id)
                if self._run:
                    self._run.total_scraped += 1

        return {"found": len(ids), "post_ids": ids}

    async def _classify_staged(self, post_ids: list[str]) -> dict:
        posts = [self._staged.pop(pid) for pid in post_ids if pid in self._staged]
        if not posts:
            return {"classified": 0, "ade_found": 0}

        records = await asyncio.to_thread(self._classifier.classify_batch, posts)
        ade_count = 0

        for record in records:
            inserted = self._db.insert_record(record, self._run.run_id if self._run else "unknown")
            if inserted and record.is_ade and self._run:
                self._run.total_ade += 1
                self._run.by_source[record.source] = self._run.by_source.get(record.source, 0) + 1
                self._run.by_severity[record.severity] = self._run.by_severity.get(record.severity, 0) + 1
                ade_count += 1

        return {"classified": len(records), "ade_found": ade_count}
