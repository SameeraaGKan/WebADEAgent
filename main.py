#!/usr/bin/env python3
"""
MedicalWebScrapingAgent — Pharmacovigilance ADE Scraper
Usage: python main.py --drug "ibuprofen" --reaction "GI bleeding" [--limit 50] [--output report.md]
"""
from __future__ import annotations

import argparse
import asyncio
import os
import sys
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

load_dotenv()

console = Console()


def _check_env() -> list[str]:
    missing = []
    for var in ("ANTHROPIC_API_KEY", "TAVILY_API_KEY"):
        if not os.environ.get(var):
            missing.append(var)
    return missing


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Scrape the internet for patient-reported adverse drug events.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --drug ibuprofen --reaction "GI bleeding"
  python main.py --drug metformin --limit 100 --output metformin_ades.md
  python main.py --drug "semaglutide" --reaction "pancreatitis" --since 2024-01-01
""",
    )
    parser.add_argument("--drug", required=True, help="Drug name (brand or generic)")
    parser.add_argument("--reaction", default=None, help="Specific adverse reaction to focus on (optional)")
    parser.add_argument("--limit", type=int, default=50, help="Total posts to fetch across all sources (default: 50)")
    parser.add_argument("--since", default=None, help="Only look at posts from this date onward (YYYY-MM-DD)")
    parser.add_argument("--output", default=None, help="Output markdown report path (default: auto-named)")
    parser.add_argument("--db", default="ade.db", help="SQLite database path (default: ade.db)")
    return parser.parse_args()


async def _main() -> None:
    args = _parse_args()

    console.print(Panel.fit(
        f"[bold cyan]Medical ADE Scraping Agent[/bold cyan]\n"
        f"Drug: [yellow]{args.drug}[/yellow]  |  "
        f"Reaction: [yellow]{args.reaction or 'any'}[/yellow]  |  "
        f"Limit: [yellow]{args.limit}[/yellow]",
        border_style="cyan",
    ))

    missing = _check_env()
    if missing:
        console.print(f"[red]Warning: Missing environment variables: {', '.join(missing)}[/red]")
        console.print("[dim]Copy .env.example to .env and fill in your API keys.[/dim]")
        if "ANTHROPIC_API_KEY" in missing:
            console.print("[red]ANTHROPIC_API_KEY is required. Exiting.[/red]")
            sys.exit(1)

    since: datetime | None = None
    if args.since:
        try:
            since = datetime.strptime(args.since, "%Y-%m-%d")
        except ValueError:
            console.print(f"[red]Invalid --since date '{args.since}'. Use YYYY-MM-DD format.[/red]")
            sys.exit(1)

    from storage.db import Database
    from agent.orchestrator import Orchestrator
    from reporter.report import generate_report

    db = Database(Path(args.db))
    orchestrator = Orchestrator(db)

    console.print(f"\n[bold]Starting agent run...[/bold]\n")

    run = await orchestrator.run(
        drug=args.drug,
        reaction=args.reaction,
        limit=args.limit,
        since=since,
    )

    records = db.get_ade_records(run.run_id)

    # Print results table
    table = Table(title=f"ADE Records Found — {run.drug}", show_lines=True)
    table.add_column("Source", style="cyan", width=10)
    table.add_column("Reaction", style="white")
    table.add_column("Severity", style="magenta", width=10)
    table.add_column("Outcome", style="yellow", width=12)
    table.add_column("Conf", justify="right", width=6)

    for r in records[:20]:
        table.add_row(
            r.source,
            r.adverse_event[:60],
            r.severity,
            r.outcome,
            f"{r.confidence:.0%}",
        )

    console.print(table)

    if len(records) > 20:
        console.print(f"[dim]... and {len(records) - 20} more. See the report for full details.[/dim]")

    output_path = Path(args.output) if args.output else None
    report_file = generate_report(run, records, output_path)

    console.print(f"\n[green]Report saved:[/green] {report_file}")
    console.print(f"[green]Database:[/green] {args.db}")
    console.print(
        f"\n[bold]Summary:[/bold] Scraped {run.total_scraped} posts, "
        f"found [bold yellow]{run.total_ade}[/bold yellow] confirmed ADE reports."
    )


if __name__ == "__main__":
    asyncio.run(_main())
