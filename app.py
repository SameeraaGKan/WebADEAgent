"""
Pharmacovigilance ADE Scraping Agent — Streamlit UI
Run with: streamlit run app.py
"""
from __future__ import annotations

import asyncio
import os
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ADE Scraping Agent",
    page_icon="💊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
[data-testid="stMetric"] { background: rgba(255,255,255,0.04); border-radius: 10px; padding: 12px 16px; }
.ade-excerpt { border-left: 3px solid #ff4b4b; padding-left: 12px; color: #ddd; font-style: italic; }
</style>
""", unsafe_allow_html=True)

# ── Constants ─────────────────────────────────────────────────────────────────
TOOL_ICONS = {
    "search_web": "🌐",
    "search_reddit": "🔴",
    "search_drug_reviews": "💊",
    "search_twitter": "🐦",
    "search_openfda": "🏛️",
    "classify_posts": "🤖",
    "finish_search": "✅",
}

SEVERITY_COLORS = {
    "severe": "#ff4b4b",
    "moderate": "#ffa500",
    "mild": "#2ecc71",
    "unknown": "#888888",
}

SOURCE_COLORS = {
    "reddit": "#FF4500",
    "tavily": "#1a73e8",
    "drugs_com": "#0066cc",
    "webmd": "#003087",
    "nitter": "#1da1f2",
    "openfda": "#005ea2",
}

# ── Session state ─────────────────────────────────────────────────────────────
for key, default in [("last_run_id", None), ("run_active", False)]:
    if key not in st.session_state:
        st.session_state[key] = default

DRUG_SUGGESTIONS = [
    "Ibuprofen", "Aspirin", "Metformin", "Ozempic",
    "Lisinopril", "Amoxicillin", "Prednisone", "Atorvastatin",
]

REACTION_SUGGESTIONS = [
    "Nausea", "GI bleeding", "Liver damage", "Rash",
    "Dizziness", "Chest pain", "Pancreatitis", "Kidney failure",
]


# ── Helpers ───────────────────────────────────────────────────────────────────
def get_db():
    from storage.db import Database
    return Database(Path("ade.db"))


def records_to_df(records) -> pd.DataFrame:
    if not records:
        return pd.DataFrame()
    return pd.DataFrame([{
        "Source": r.source,
        "Drug": r.drug_name,
        "Adverse Event": r.adverse_event,
        "Severity": r.severity,
        "Confidence": r.confidence,
        "Outcome": r.outcome,
        "Age": r.patient_age or "—",
        "Sex": r.patient_sex or "—",
        "Posted": r.posted_at.date() if r.posted_at else None,
        "Excerpt": r.verbatim_excerpt,
        "URL": r.url,
    } for r in records])


def _run_agent(drug, reaction, limit, since_dt, status):
    """Runs the async orchestrator synchronously; updates the st.status container."""
    from storage.db import Database
    from agent.orchestrator import Orchestrator
    from reporter.report import generate_report

    db = Database(Path("ade.db"))
    orch = Orchestrator(db)

    log_area = status.container()

    def on_tool_call(tool_name: str, inputs: dict, result: dict) -> None:
        icon = TOOL_ICONS.get(tool_name, "⚙️")
        drug_arg = inputs.get("drug", "")

        if tool_name in ("search_web", "search_reddit", "search_drug_reviews",
                         "search_twitter", "search_openfda"):
            n = result.get("found", 0)
            detail = f"**{n}** new posts found for `{drug_arg}`"
        elif tool_name == "classify_posts":
            classified = result.get("classified", 0)
            ade = result.get("ade_found", 0)
            detail = f"classified **{classified}** posts → **{ade}** confirmed ADE"
        elif tool_name == "finish_search":
            detail = inputs.get("summary", "Search complete")
        else:
            detail = str(inputs)

        log_area.markdown(f"{icon} **{tool_name}** — {detail}")

    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

    loop = asyncio.new_event_loop()
    try:
        run = loop.run_until_complete(
            orch.run(drug, reaction, limit, since_dt, on_tool_call=on_tool_call)
        )
    finally:
        loop.close()

    # Generate report
    all_records = db.get_ade_records(run.run_id)
    generate_report(run, all_records)

    return run


def _get_history():
    try:
        db = get_db()
        with db._conn() as conn:
            rows = conn.execute(
                "SELECT id, drug, reaction, started_at, total_scraped, total_ade "
                "FROM runs ORDER BY started_at DESC LIMIT 30"
            ).fetchall()
        return [dict(r) for r in rows]
    except Exception:
        return []


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 💊 ADE Search")
    st.markdown("---")

    drug_input = st.text_input("Drug Name *", placeholder="e.g. ibuprofen")
    st.caption("e.g. " + "  ·  ".join(DRUG_SUGGESTIONS))

    st.markdown("")

    reaction_input = st.text_input("Adverse Reaction", placeholder="e.g. GI bleeding (optional)")
    st.caption("e.g. " + "  ·  ".join(REACTION_SUGGESTIONS))
    limit_input = st.slider("Posts per source", min_value=5, max_value=50, value=15, step=5)
    since_input = st.date_input("Posts since", value=None, help="Leave empty to search all time")

    st.markdown("---")

    run_btn = st.button(
        "🔍 Run Search",
        type="primary",
        use_container_width=True,
        disabled=not drug_input or st.session_state.run_active,
    )

    st.markdown("---")
    st.markdown("**API Keys**")
    for var, label in [("ANTHROPIC_API_KEY", "Anthropic"), ("TAVILY_API_KEY", "Tavily")]:
        if os.environ.get(var):
            st.success(f"✓ {label}", icon="✅")
        else:
            st.error(f"✗ {label} missing", icon="❌")


# ── Main layout ───────────────────────────────────────────────────────────────
st.title("💊 Pharmacovigilance ADE Scraping Agent")
st.caption("Finds patient-reported adverse drug events across Reddit, Drugs.com, WebMD, Twitter/X, and the FDA FAERS database.")

tab_run, tab_results, tab_report, tab_history = st.tabs(
    ["🔄 Run", "📊 Results", "📄 Report", "🕒 History"]
)

# ── Tab: Run ──────────────────────────────────────────────────────────────────
with tab_run:
    if run_btn and drug_input:
        st.session_state.run_active = True
        since_dt = (
            datetime(since_input.year, since_input.month, since_input.day)
            if since_input else None
        )

        with st.status(
            f"Searching for **{drug_input}** adverse events...", expanded=True
        ) as status:
            run = _run_agent(
                drug_input,
                reaction_input or None,
                limit_input * 5,
                since_dt,
                status,
            )
            status.update(
                label=f"✅ Done — {run.total_ade} ADE reports confirmed from {run.total_scraped} posts scraped",
                state="complete",
                expanded=False,
            )

        st.session_state.last_run_id = run.run_id
        st.session_state.run_active = False

        st.success(
            f"Found **{run.total_ade}** confirmed ADE reports. "
            "Switch to the **Results** or **Report** tab."
        )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Posts Scraped", run.total_scraped)
        m2.metric("ADE Confirmed", run.total_ade)
        m3.metric("Sources Hit", len(run.by_source))
        m4.metric("Severe", run.by_severity.get("severe", 0))

    elif not st.session_state.last_run_id:
        st.markdown("""
### How it works

Enter a drug name and optional reaction in the sidebar, then click **Run Search**.

| Step | What happens |
|------|-------------|
| 🤖 Agent plans | Claude decides which sources to query and with what search terms |
| 🔍 Parallel search | 5 sources are queried: Tavily, Reddit, Drugs.com/WebMD, Nitter (Twitter), OpenFDA |
| 🧠 Classify | Each post is analysed by Claude — is this a real first-person ADE report? |
| 📋 Extract | Drug name, reaction, severity, demographics, and outcome are extracted |
| 💾 Store | Results saved to SQLite (deduplicated by URL) |
| 📄 Report | A markdown report is generated |

---

**Sources covered:**

| Source | Coverage |
|--------|----------|
| 🌐 Tavily | Broad web: forums, blogs, news articles |
| 🔴 Reddit | 14 patient subreddits (r/AskDocs, r/ChronicIllness, etc.) |
| 💊 Drugs.com / WebMD | Patient drug reviews |
| 🐦 Twitter/X (Nitter) | Public tweets |
| 🏛️ OpenFDA | Official FDA FAERS adverse event database |
        """)

# ── Tab: Results ──────────────────────────────────────────────────────────────
with tab_results:
    run_id = st.session_state.last_run_id

    if not run_id:
        st.info("No results yet — run a search first.")
    else:
        db = get_db()
        records = db.get_ade_records(run_id)

        if not records:
            st.warning("No confirmed ADE reports found for this run.")
        else:
            # Metrics
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("ADE Records", len(records))
            m2.metric("Severe", sum(1 for r in records if r.severity == "severe"))
            m3.metric("Moderate", sum(1 for r in records if r.severity == "moderate"))
            m4.metric("High Confidence (≥80%)", sum(1 for r in records if r.confidence >= 0.8))

            st.markdown("---")

            # Charts
            c1, c2 = st.columns(2)

            with c1:
                sev_counts = {}
                for r in records:
                    sev_counts[r.severity] = sev_counts.get(r.severity, 0) + 1
                fig = px.bar(
                    x=list(sev_counts.keys()),
                    y=list(sev_counts.values()),
                    color=list(sev_counts.keys()),
                    color_discrete_map=SEVERITY_COLORS,
                    title="ADE Reports by Severity",
                    labels={"x": "Severity", "y": "Count", "color": "Severity"},
                )
                fig.update_layout(showlegend=False, height=300, margin=dict(t=40, b=0))
                st.plotly_chart(fig, use_container_width=True)

            with c2:
                src_counts = {}
                for r in records:
                    src_counts[r.source] = src_counts.get(r.source, 0) + 1
                fig2 = px.pie(
                    names=list(src_counts.keys()),
                    values=list(src_counts.values()),
                    color=list(src_counts.keys()),
                    color_discrete_map=SOURCE_COLORS,
                    title="ADE Reports by Source",
                    hole=0.45,
                )
                fig2.update_layout(height=300, margin=dict(t=40, b=0))
                st.plotly_chart(fig2, use_container_width=True)

            st.markdown("---")

            # Filters
            fc1, fc2, fc3 = st.columns(3)
            sev_filter = fc1.multiselect(
                "Severity",
                ["severe", "moderate", "mild", "unknown"],
                default=["severe", "moderate", "mild", "unknown"],
            )
            src_filter = fc2.multiselect(
                "Source",
                sorted(set(r.source for r in records)),
                default=sorted(set(r.source for r in records)),
            )
            min_conf = fc3.slider("Min confidence", 0.0, 1.0, 0.0, 0.05, format="%.0f%%")

            filtered = [
                r for r in records
                if r.severity in sev_filter
                and r.source in src_filter
                and r.confidence >= min_conf
            ]

            st.caption(f"Showing **{len(filtered)}** of {len(records)} ADE records")

            df = records_to_df(filtered)
            if not df.empty:
                st.dataframe(
                    df.drop(columns=["Excerpt"]),
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Confidence": st.column_config.ProgressColumn(
                            "Confidence", min_value=0, max_value=1, format="%.0f%%"
                        ),
                        "URL": st.column_config.LinkColumn("Source URL"),
                        "Posted": st.column_config.DateColumn("Posted"),
                    },
                )

            # Verbatim excerpts
            st.markdown("---")
            st.markdown("### Verbatim Excerpts")
            st.caption("The key sentences Claude extracted from each post.")

            for r in filtered[:15]:
                sev_color = SEVERITY_COLORS.get(r.severity, "#888")
                with st.expander(
                    f"[{r.source.upper()}] **{r.adverse_event}** "
                    f"— {r.severity.upper()} — {r.confidence:.0%} confidence"
                ):
                    st.markdown(
                        f'<div class="ade-excerpt">{r.verbatim_excerpt}</div>',
                        unsafe_allow_html=True,
                    )
                    st.markdown("")
                    info_cols = st.columns(4)
                    info_cols[0].markdown(f"**Drug:** {r.drug_name}")
                    info_cols[1].markdown(f"**Outcome:** {r.outcome}")
                    info_cols[2].markdown(f"**Patient:** {r.patient_age or '?'} / {r.patient_sex or '?'}")
                    info_cols[3].markdown(f"[View source ↗]({r.url})")

# ── Tab: Report ───────────────────────────────────────────────────────────────
with tab_report:
    run_id = st.session_state.last_run_id

    if not run_id:
        st.info("No report yet — run a search first.")
    else:
        report_files = sorted(
            Path(".").glob("report_*.md"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )

        if not report_files:
            st.warning("No report file found on disk.")
        else:
            report_path = report_files[0]
            report_text = report_path.read_text(encoding="utf-8")

            dl, _, name_col = st.columns([1, 3, 2])
            dl.download_button(
                "⬇️ Download Report",
                data=report_text,
                file_name=report_path.name,
                mime="text/markdown",
                type="primary",
            )
            name_col.caption(f"File: `{report_path.name}`")

            st.markdown("---")
            st.markdown(report_text)

# ── Tab: History ──────────────────────────────────────────────────────────────
with tab_history:
    history = _get_history()

    if not history:
        st.info("No previous runs found.")
    else:
        history_df = pd.DataFrame([{
            "Run ID": r["id"],
            "Drug": r["drug"],
            "Reaction": r["reaction"] or "any",
            "Started": r["started_at"],
            "Posts Scraped": r["total_scraped"],
            "ADE Found": r["total_ade"],
        } for r in history])

        event = st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True,
            on_select="rerun",
            selection_mode="single-row",
        )

        if event.selection.rows:
            selected = history_df.iloc[event.selection.rows[0]]
            st.session_state.last_run_id = selected["Run ID"]
            st.success(
                f"Loaded run `{selected['Run ID']}` ({selected['Drug']}) "
                f"— switch to **Results** to view."
            )
