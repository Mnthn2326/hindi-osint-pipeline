"""Sacred Consensus Research Demonstration Dashboard.

Upgrades the operational Hindi OSINT dashboard into a 4-section academic demonstration
interface while preserving optional Live Production FastAPI integration.
"""

import os
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Optional

# Ensure project root is importable when launched via `streamlit run dashboard/app.py`
_ROOT_DIR = str(Path(__file__).resolve().parent.parent)
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

import requests
import streamlit as st
from dotenv import load_dotenv

from dashboard.data_loader import (
    extract_case_study_event_intelligence,
    extract_corpus_event_intelligence,
    load_all_research_artifacts,
    load_dataset_metadata,
    load_dictionary_matcher,
    load_real_corpus_data,
)
from dashboard.views import (
    render_section1_event_intelligence,
    render_section2_narrative_consensus,
    render_section3_temporal_analysis,
    render_section4_research_benchmarking,
)

load_dotenv()
API_URL = os.getenv("API_URL", "http://localhost:8000")

MODE_CASE_STUDIES = "Real-World Case Studies (Annotated Real Events)"
MODE_CORPUS = "Collected Hindi News Corpus (Full Dataset)"
MODE_LIVE_API = "Live Production FastAPI Pipeline"

st.set_page_config(
    page_title="Sacred Consensus — Hindi OSINT Research Interface",
    layout="wide",
)
st.title("Sacred Consensus: Multi-Source Hindi OSINT Research Interface")
st.caption(
    "Adaptive, trust-weighted, entity-level media framing consensus and statistical validation workbench."
)


def _auth_headers(api_key: str) -> Dict[str, str]:
    return {"X-API-Key": api_key.strip()} if api_key.strip() else {}


@st.cache_data(ttl=300)
def _cached_artifacts() -> Dict[str, Any]:
    return load_all_research_artifacts()


@st.cache_data(ttl=300)
def _cached_dataset_meta() -> Dict[str, Any]:
    return load_dataset_metadata()


@st.cache_data(ttl=300)
def _cached_corpus() -> Dict[str, Any]:
    return load_real_corpus_data()


@st.cache_resource
def _cached_dict_tools() -> Dict[str, Any]:
    return load_dictionary_matcher()


@st.cache_data(ttl=10)
def fetch_live_json(path: str, params_items: Optional[tuple] = None) -> Any:
    try:
        params = dict(params_items) if params_items else None
        r = requests.get(f"{API_URL}{path}", params=params, timeout=5)
        r.raise_for_status()
        return r.json()
    except Exception as exc:
        st.error(f"Live API unreachable ({path}): {exc}")
        return None


artifacts = _cached_artifacts()
dataset_meta = _cached_dataset_meta()
case_studies_root = artifacts.get("case_studies") or {}
case_studies = list(case_studies_root.get("case_studies", []))
stats_report = dataset_meta.get("statistics_report") or {}

# ── Sidebar: Mode Selection, Corpus Metadata & Event Picker ────────────
selected_case_study: Optional[Dict[str, Any]] = None
event_intel: Optional[Dict[str, Any]] = None
live_impacts: Optional[Dict[str, Any]] = None
live_drift: Optional[Dict[str, Any]] = None
live_sources: Optional[list] = None
live_override_fn = None
auto_refresh = False

with st.sidebar:
    st.header("Research Mode & Source")
    data_mode = st.radio(
        "Select data layer:",
        [MODE_CASE_STUDIES, MODE_CORPUS, MODE_LIVE_API],
        key="data_mode",
    )

    if stats_report:
        totals = stats_report.get("corpus_totals", {})
        ev_dist = stats_report.get("event_distribution", {})
        dup_stats = stats_report.get("duplication_and_syndication", {})
        t_cov = stats_report.get("temporal_coverage", {})
        with st.expander("Corpus & Experiment Metadata", expanded=False):
            st.markdown(
                f"- **Kept Hindi/Code-Mixed Articles:** `{totals.get('kept_hindi_and_codemixed', 'N/A')}`\n"
                f"- **Candidate Events:** `{ev_dist.get('total_candidate_events', 'N/A')}` "
                f"(`{ev_dist.get('multi_article_events', 'N/A')}` multi-article, "
                f"`{ev_dist.get('multi_outlet_events', 'N/A')}` multi-outlet)\n"
                f"- **Outlets Covered:** `{len(stats_report.get('outlet_distribution', {}))}`\n"
                f"- **Cross-Outlet Syndicated Clusters:** `{dup_stats.get('cross_outlet_syndication_clusters', 'N/A')}`\n"
                f"- **Temporal Window:** `{str(t_cov.get('earliest_published_at', ''))[:10]}` -> `{str(t_cov.get('latest_published_at', ''))[:10]}`"
            )

    st.markdown("---")

    if data_mode == MODE_CASE_STUDIES:
        if not case_studies:
            st.warning("No case study JSON found (`research/results/case_studies_results.json`).")
        else:
            cs_map = {f"{cs['title']} ({cs['num_articles']} art)": cs for cs in case_studies}
            chosen_title = st.selectbox("Select real-world case study:", list(cs_map.keys()), key="cs_select")
            selected_case_study = cs_map[chosen_title]
            event_intel = extract_case_study_event_intelligence(selected_case_study)

    elif data_mode == MODE_CORPUS:
        corpus = _cached_corpus()
        all_ev = corpus.get("events", [])
        all_art = corpus.get("articles", [])
        min_size = st.slider("Minimum articles per candidate event:", 1, 15, 2, key="corpus_min_size")
        search_q = st.text_input("Filter corpus event text:", placeholder="e.g. RBI, Sensex, मोदी...", key="corpus_search")
        filtered_ev = [
            ev
            for ev in all_ev
            if int(ev.get("article_count", 1)) >= min_size
            and (not search_q.strip() or search_q.strip().lower() in ev.get("representative_text", "").lower())
        ]
        st.caption(f"Showing `{len(filtered_ev)}` matching events out of `{len(all_ev)}`.")
        if filtered_ev:
            ev_labels = {
                f"[{ev['candidate_event_id']}] ({ev['article_count']} art / {ev['unique_outlets']} outlets) {ev['representative_text'][:48]}...": ev
                for ev in filtered_ev[:100]
            }
            chosen_lbl = st.selectbox("Select corpus event:", list(ev_labels.keys()), key="corpus_ev_select")
            event_intel = extract_corpus_event_intelligence(
                ev_labels[chosen_lbl],
                all_art,
                _cached_dict_tools(),
            )

    else:
        # Live FastAPI Operational Mode
        api_key_input = st.text_input(
            "API Key (optional)",
            value=os.getenv("OSINT_API_KEY", ""),
            type="password",
        )
        c_run, c_ref = st.columns(2)
        with c_run:
            if st.button("Run Pipeline"):
                try:
                    res = requests.post(f"{API_URL}/pipeline/run", headers=_auth_headers(api_key_input), timeout=5)
                    res.raise_for_status()
                    st.success("Pipeline triggered!")
                except Exception as exc:
                    st.error(f"Trigger failed: {exc}")
        with c_ref:
            if st.button("Refresh"):
                st.cache_data.clear()
                st.rerun()

        auto_refresh = st.checkbox("Auto-refresh (30s)", value=False)
        search_query = st.text_input("Search live events", placeholder="e.g. आरबीआई, निफ्टी...")
        use_date_filter = st.checkbox("Filter by date range", value=False)
        date_range = st.date_input("Date range", value=(date.today() - timedelta(days=30), date.today())) if use_date_filter else None

        if search_query.strip():
            live_events = fetch_live_json("/events/search", params_items=(("q", search_query.strip()), ("limit", 100))) or []
        else:
            q_params = [("limit", 100), ("offset", 0)]
            if use_date_filter and isinstance(date_range, tuple) and len(date_range) == 2:
                q_params.extend([
                    ("from_date", datetime.combine(date_range[0], datetime.min.time()).isoformat()),
                    ("to_date", datetime.combine(date_range[1], datetime.max.time()).isoformat()),
                ])
            live_events = fetch_live_json("/events", params_items=tuple(q_params)) or []

        if live_events:
            ev_opts = {
                f"[{e['event_id']}] {e['representative_text'][:50]}...": e["event_id"]
                for e in live_events
            }
            sel_ev_lbl = st.selectbox("Select live event:", list(ev_opts.keys()))
            sel_eid = ev_opts[sel_ev_lbl]
            live_impacts = fetch_live_json(f"/events/{sel_eid}/impacts")
            if live_impacts:
                entities_payload = live_impacts.get("entities", [])
                art_rows = []
                ev_rows = []
                outlets_seen = set()
                for ent in entities_payload:
                    for src in ent.get("sources", []):
                        outlets_seen.add(src.get("outlet", "unknown"))
                        art_rows.append(
                            {
                                "Short ID": src.get("post_id", "-"),
                                "Outlet": src.get("outlet", "unknown"),
                                "Published At": str(src.get("published_at", ""))[:19],
                                "Entity": ent["canonical_name"],
                                "Cleaned Text": src.get("source_text", ""),
                            }
                        )
                        ev_rows.append(
                            {
                                "Outlet": src.get("outlet", "unknown"),
                                "Entity": ent["canonical_name"],
                                "Reported Impact": str(src.get("impact_label", "neutral")).upper(),
                                "Confidence": round(float(src.get("confidence", 0.0)), 3),
                                "Evidence Sentence": src.get("evidence_sentence", ""),
                            }
                        )
                event_intel = {
                    "provenance": "LIVE PRODUCTION FASTAPI PIPELINE",
                    "event_id": sel_eid,
                    "title": live_impacts.get("representative_text", f"Event #{sel_eid}")[:140],
                    "domain": "Live Production Stream",
                    "num_articles": len(art_rows),
                    "outlets": sorted(outlets_seen),
                    "entity_nodes": [
                        {
                            "entity_id": ent["entity_id"],
                            "canonical_name": ent["canonical_name"],
                            "entity_type": ent.get("entity_type", "Entity"),
                            "in_dictionary": True,
                            "consensus_label": ent.get("consensus_label", "neutral"),
                            "num_sources": ent.get("num_sources", 0),
                        }
                        for ent in entities_payload
                    ],
                    "article_rows": art_rows,
                    "evidence_rows": ev_rows,
                }
                if entities_payload:
                    ent_pick = st.selectbox(
                        "Inspect live entity drift:",
                        [f"[{e['entity_id']}] {e['canonical_name']}" for e in entities_payload],
                    )
                    chosen_ent_id = int(ent_pick.split("]")[0].strip("["))
                    live_drift = fetch_live_json(f"/entities/{chosen_ent_id}/drift")
        live_sources = fetch_live_json("/sources")

        def _apply_live_override(outlet: str, status_val: str) -> None:
            try:
                resp = requests.post(
                    f"{API_URL}/sources/{outlet}/status",
                    json={"status": status_val},
                    headers=_auth_headers(api_key_input),
                    timeout=5,
                )
                resp.raise_for_status()
                st.cache_data.clear()
                st.success(f"Updated {outlet} -> {status_val.upper()}")
                st.rerun()
            except Exception as exc:
                st.error(f"Update failed: {exc}")

        live_override_fn = _apply_live_override

# ── Four Primary Research Demonstration Sections ───────────────────────
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "SECTION 1: EVENT INTELLIGENCE",
        "SECTION 2: NARRATIVE CONSENSUS",
        "SECTION 3: TEMPORAL ANALYSIS",
        "SECTION 4: RESEARCH BENCHMARKING",
    ]
)

with tab1:
    render_section1_event_intelligence(event_intel, mode_label=data_mode)

with tab2:
    render_section2_narrative_consensus(selected_case_study, live_consensus_data=live_impacts)

with tab3:
    render_section3_temporal_analysis(
        selected_case_study,
        global_trust_trajectory=case_studies_root.get("global_trust_trajectory"),
        live_sources=live_sources,
        live_drift=live_drift,
        live_api_override_fn=live_override_fn,
    )

with tab4:
    render_section4_research_benchmarking(artifacts, dataset_meta)

if auto_refresh:
    time.sleep(30)
    st.cache_data.clear()
    st.rerun()
