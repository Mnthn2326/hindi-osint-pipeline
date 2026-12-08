"""Streamlit Dashboard (Phase 8 + Narrative Drift, Source Quarantine, Search & Alerts)."""

import html
import os
import time
from datetime import date, datetime, timedelta
from typing import Any, Dict, Optional

import altair as alt
import pandas as pd
import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()
API_URL = os.getenv("API_URL", "http://localhost:8000")

# Semantic colors per docs/design.md
COLORS = {
    "positive": "#2E9E5B",
    "negative": "#E0654F",
    "neutral": "#9AA0AC",
    "mixed": "#E0A83F",
}

STATUS_COLORS = {
    "ESCALATING": "#E0654F",
    "CONTESTED": "#E0A83F",
    "IMPROVING": "#2E9E5B",
    "STABLE": "#2F9E8F",
    "authenticated": "#2E9E5B",
    "watchlist": "#E0A83F",
    "blocked": "#E0654F",
}

st.set_page_config(page_title="Hindi OSINT Entity Impact Dashboard", layout="wide")
st.title("Hindi OSINT Entity Impact Dashboard")


def _auth_headers(api_key: str) -> Dict[str, str]:
    return {"X-API-Key": api_key.strip()} if api_key.strip() else {}


@st.cache_data(ttl=10)
def fetch_json(path: str, params_items: Optional[tuple] = None):
    try:
        params = dict(params_items) if params_items else None
        r = requests.get(f"{API_URL}{path}", params=params, timeout=10)
        r.raise_for_status()
        return r.json()
    except Exception as exc:
        st.error(f"Error fetching {path}: {exc}")
        return None


def format_badge(label: str, color_map: dict) -> str:
    color = color_map.get(label, color_map.get(label.lower(), "#9AA0AC"))
    safe_label = html.escape(label.upper())
    return f"<span style='color: {color}; font-weight: bold;'>{safe_label}</span>"


def build_event_entity_dot(event_id: int, entities: list) -> str:
    """Build a Graphviz DOT graph linking the event node to impacted entities."""
    lines = [
        "digraph G {",
        '  rankdir="LR";',
        '  node [shape="box", style="rounded,filled", fontname="Arial"];',
        f'  "event_{event_id}" [label="Event #{event_id}", fillcolor="#1F2937", fontcolor="white"];',
    ]
    for ent in entities:
        eid = ent["entity_id"]
        cname = str(ent["canonical_name"]).replace('"', '\\"')
        lbl = str(ent.get("consensus_label", "neutral")).lower()
        fill = COLORS.get(lbl, "#9AA0AC")
        lines.append(
            f'  "ent_{eid}" [label="{cname}\\n({lbl.upper()})", fillcolor="{fill}", fontcolor="white"];'
        )
        lines.append(
            f'  "event_{event_id}" -> "ent_{eid}" [label="{ent.get("num_sources", 0)} src"];'
        )
    lines.append("}")
    return "\n".join(lines)


with st.sidebar:
    st.header("Automation & System")
    p_status = None
    try:
        r_stat = requests.get(f"{API_URL}/pipeline/status", timeout=3)
        if r_stat.ok:
            p_status = r_stat.json()
    except Exception:
        p_status = None

    if p_status:
        st.caption(f"Pipeline state: `{p_status.get('state', 'unknown').upper()}`")

    stats_data = fetch_json("/stats")
    if stats_data:
        sc1, sc2 = st.columns(2)
        sc1.metric("Events", stats_data.get("events", 0))
        sc2.metric("Entities", stats_data.get("entities", 0))

    api_key_input = st.text_input(
        "API Key (if enabled)",
        value=os.getenv("OSINT_API_KEY", ""),
        type="password",
        help="Required for Run Pipeline and Governance Override when OSINT_API_KEY is set.",
    )

    c_run, c_ref = st.columns(2)
    with c_run:
        if st.button("Run Pipeline"):
            try:
                res = requests.post(
                    f"{API_URL}/pipeline/run",
                    headers=_auth_headers(api_key_input),
                    timeout=5,
                )
                res.raise_for_status()
                st.success("Pipeline triggered!")
            except Exception as exc:
                st.error(f"Trigger failed: {exc}")
    with c_ref:
        if st.button("Refresh"):
            st.cache_data.clear()
            st.rerun()

    auto_refresh = st.checkbox("Auto-refresh (30s)", value=False)
    st.markdown("---")

    st.header("Event Filters")
    search_query = st.text_input("Search events", placeholder="e.g. आरबीआई, निफ्टी, रुपया...")
    use_date_filter = st.checkbox("Filter by date range", value=False)
    date_range = None
    if use_date_filter:
        default_start = date.today() - timedelta(days=30)
        date_range = st.date_input("Date range", value=(default_start, date.today()))

# Top-level active alerts banner
active_alerts = fetch_json("/alerts") or []
high_alerts = [a for a in active_alerts if a.get("severity") == "high"]
if high_alerts:
    st.error(
        f"🚨 {len(high_alerts)} high-severity alert(s): "
        + "; ".join(f"{a['title']} ({a['detail']})" for a in high_alerts[:3])
    )
elif active_alerts:
    st.warning(f"⚠️ {len(active_alerts)} active alert(s) detected. See the Alerts & System tab.")

tab_events, tab_drift, tab_sources, tab_alerts = st.tabs(
    [
        "Event Impact & Evidence",
        "Narrative Drift & Criticality",
        "Source Credibility & Quarantine",
        f"Alerts & System ({len(active_alerts)})",
    ]
)

# ── Tab 1: Event Impact & Evidence ─────────────────────────────────
with tab_events:
    if search_query.strip():
        events = fetch_json(
            "/events/search",
            params_items=(("q", search_query.strip()), ("limit", 100)),
        ) or []
    else:
        query_params = [("limit", 100), ("offset", 0)]
        if use_date_filter and isinstance(date_range, tuple) and len(date_range) == 2:
            start_dt = datetime.combine(date_range[0], datetime.min.time()).isoformat()
            end_dt = datetime.combine(date_range[1], datetime.max.time()).isoformat()
            query_params.extend([("from_date", start_dt), ("to_date", end_dt)])
        events = fetch_json("/events", params_items=tuple(query_params)) or []

    if not events:
        st.info("No events found matching the current filters, or API is down.")
    else:
        st.sidebar.header("Events")
        event_options = {}
        for e in events:
            short_text = e["representative_text"][:60] + (
                "..." if len(e["representative_text"]) > 60 else ""
            )
            label = f"[{e['event_id']}] {short_text}"
            event_options[label] = e["event_id"]

        selected_event_label = st.sidebar.radio("Select an event:", list(event_options.keys()))
        selected_event_id = event_options[selected_event_label]

        data = fetch_json(f"/events/{selected_event_id}/impacts")
        if not data:
            st.warning("No impact data available for this event.")
        else:
            st.subheader("Event Text")
            st.write(data["representative_text"])

            entities = data.get("entities", [])
            if not entities:
                st.info("No entities detected for this event.")
            else:
                badges = " ".join(
                    [
                        f"<span style='background-color: #2F9E8F; color: white; padding: 4px 8px; "
                        f"border-radius: 4px; margin-right: 8px;'>"
                        f"{html.escape(e['canonical_name'])} ({html.escape(e.get('entity_type', 'Entity'))})"
                        f"</span>"
                        for e in entities
                    ]
                )
                st.markdown(f"**Entities Affected:** <br/> {badges}", unsafe_allow_html=True)

                with st.expander("Entity Relationship Graph", expanded=False):
                    st.graphviz_chart(build_event_entity_dot(selected_event_id, entities))

                st.markdown("---")

                st.subheader("Per-Source Impact & Evidence")
                table_data = []
                for ent in entities:
                    for src in ent["sources"]:
                        evidence = src.get("evidence_sentence") or src.get("source_text", "")
                        pub = src.get("published_at") or ""
                        table_data.append(
                            {
                                "Entity": ent["canonical_name"],
                                "Outlet": src.get("outlet", "unknown"),
                                "Published": str(pub)[:19],
                                "Impact": src["impact_label"].upper(),
                                "Confidence": round(src["confidence"], 2),
                                "Evidence Sentence": evidence[:140] + ("..." if len(evidence) > 140 else ""),
                            }
                        )

                if table_data:
                    df_impacts = pd.DataFrame(table_data)
                    st.dataframe(df_impacts, use_container_width=True)
                    st.download_button(
                        "Export Event Impacts (CSV)",
                        data=df_impacts.to_csv(index=False).encode("utf-8"),
                        file_name=f"event_{selected_event_id}_impacts.csv",
                        mime="text/csv",
                    )
                else:
                    st.write("No source impacts found.")

                st.markdown("---")
                st.subheader("Consensus & Disagreement")

                def _render_consensus_card(ent):
                    st.markdown(f"#### {html.escape(ent['canonical_name'])}")
                    lbl_html = format_badge(ent["consensus_label"], COLORS)
                    st.markdown(f"**Consensus:** {lbl_html}", unsafe_allow_html=True)
                    score = float(ent["disagreement_score"])
                    st.markdown(f"**Disagreement:** `{score:.2f}`")
                    st.progress(min(max(score, 0.0), 1.0))
                    st.caption(f"Based on {ent['num_sources']} sources")

                if len(entities) <= 4:
                    cols = st.columns(len(entities))
                    for idx, ent in enumerate(entities):
                        with cols[idx]:
                            _render_consensus_card(ent)
                else:
                    for ent in entities:
                        _render_consensus_card(ent)
                        st.markdown("<br/>", unsafe_allow_html=True)

# ── Tab 2: Narrative Drift & Criticality ───────────────────────────
with tab_drift:
    st.subheader("Entity Narrative Drift & Situation Criticality (Branch Monitor)")
    entities_list = fetch_json("/entities") or []
    if not entities_list:
        st.info("No entity consensus records available yet.")
    else:
        ent_map = {
            f"{e['canonical_name']} ({e['entity_type']})": e["entity_id"]
            for e in entities_list
        }
        selected_ent_label = st.selectbox("Select an entity to inspect:", list(ent_map.keys()))
        drift_data = fetch_json(f"/entities/{ent_map[selected_ent_label]}/drift")

        if drift_data and drift_data.get("timeline"):
            c1, c2, c3 = st.columns(3)
            with c1:
                crit_score = float(drift_data["criticality_score"])
                status_html = format_badge(drift_data["criticality_status"], STATUS_COLORS)
                st.markdown(f"**Situation Status:** {status_html}", unsafe_allow_html=True)
                st.markdown(f"**Criticality Index:** `{crit_score:.2f}`")
                st.progress(min(max(crit_score, 0.0), 1.0))
            with c2:
                st.metric("Latest Narrative Drift (ΔI)", f"{drift_data['latest_drift']:+.2f}")
            with c3:
                st.metric("Outlier Branches Flagged", int(drift_data["outlier_count"]))

            st.markdown("---")
            st.subheader("Sacred Timeline (Pruned) vs. Unpruned Raw Timeline")
            chart_rows = []
            outlier_rows = []
            for pt in drift_data["timeline"]:
                chart_rows.append(
                    {
                        "Timestamp": pd.to_datetime(pt["timestamp"]),
                        "Event ID": pt["event_id"],
                        "Consensus": pt["consensus_label"].upper(),
                        "Disagreement": round(pt["disagreement_score"], 2),
                        "Summary": pt["representative_text"][:90],
                        "Timeline": "Sacred Timeline (Pruned)",
                        "Score": pt["sacred_score"],
                    }
                )
                chart_rows.append(
                    {
                        "Timestamp": pd.to_datetime(pt["timestamp"]),
                        "Event ID": pt["event_id"],
                        "Consensus": pt["consensus_label"].upper(),
                        "Disagreement": round(pt["disagreement_score"], 2),
                        "Summary": pt["representative_text"][:90],
                        "Timeline": "Unpruned Raw Timeline",
                        "Score": pt["raw_score"],
                    }
                )
                for src in pt["sources"]:
                    outlier_rows.append(
                        {
                            "Event ID": pt["event_id"],
                            "Timestamp": str(pt["timestamp"])[:19],
                            "Outlet": src["outlet"],
                            "Source Status": src["source_status"].upper(),
                            "Impact": src["impact_label"].upper(),
                            "Signed Score": round(src["signed_score"], 2),
                            "Deviation": round(src["deviation"], 2),
                            "Outlier Branch?": "YES" if src["is_outlier"] else "NO",
                            "Evidence Sentence": src["evidence_sentence"][:120],
                        }
                    )

            df_chart = pd.DataFrame(chart_rows)
            chart = (
                alt.Chart(df_chart)
                .mark_line(point=True)
                .encode(
                    x=alt.X("Timestamp:T", title="Event Timestamp"),
                    y=alt.Y("Score:Q", title="Impact Score [-1, +1]", scale=alt.Scale(domain=[-1.05, 1.05])),
                    color=alt.Color(
                        "Timeline:N",
                        scale=alt.Scale(
                            domain=["Sacred Timeline (Pruned)", "Unpruned Raw Timeline"],
                            range=["#2E9E5B", "#E0654F"],
                        ),
                    ),
                    tooltip=["Timestamp:T", "Event ID:Q", "Timeline:N", "Score:Q", "Consensus:N", "Disagreement:Q", "Summary:N"],
                )
                .interactive()
            )
            st.altair_chart(chart, use_container_width=True)

            st.subheader("Source Branches & Outlier Detection")
            if outlier_rows:
                df_outliers = pd.DataFrame(outlier_rows)
                st.dataframe(df_outliers, use_container_width=True)
                st.download_button(
                    "Export Drift Branches (CSV)",
                    data=df_outliers.to_csv(index=False).encode("utf-8"),
                    file_name=f"entity_{ent_map[selected_ent_label]}_drift.csv",
                    mime="text/csv",
                )

            if len(ent_map) >= 2:
                with st.expander("Compare with Another Entity"):
                    other_label = st.selectbox(
                        "Comparison entity:",
                        [k for k in ent_map.keys() if k != selected_ent_label],
                    )
                    other_drift = fetch_json(f"/entities/{ent_map[other_label]}/drift")
                    if other_drift and other_drift.get("timeline"):
                        comp_rows = [
                            {
                                "Timestamp": pd.to_datetime(pt["timestamp"]),
                                "Entity": selected_ent_label,
                                "Sacred Score": pt["sacred_score"],
                            }
                            for pt in drift_data["timeline"]
                        ] + [
                            {
                                "Timestamp": pd.to_datetime(pt["timestamp"]),
                                "Entity": other_label,
                                "Sacred Score": pt["sacred_score"],
                            }
                            for pt in other_drift["timeline"]
                        ]
                        comp_chart = (
                            alt.Chart(pd.DataFrame(comp_rows))
                            .mark_line(point=True)
                            .encode(
                                x="Timestamp:T",
                                y=alt.Y("Sacred Score:Q", scale=alt.Scale(domain=[-1.05, 1.05])),
                                color="Entity:N",
                                tooltip=["Entity:N", "Timestamp:T", "Sacred Score:Q"],
                            )
                            .interactive()
                        )
                        st.altair_chart(comp_chart, use_container_width=True)
        else:
            st.info("No timeline events found for this entity.")

# ── Tab 3: Source Credibility & Quarantine ─────────────────────────
with tab_sources:
    st.subheader("Media Source Credibility & Auto-Quarantine Monitor")
    sources = fetch_json("/sources") or []
    if not sources:
        st.info("No source profiles computed yet. Run `python -m consensus.aggregate` first.")
    else:
        auth_count = sum(1 for s in sources if s["status"] == "authenticated")
        watch_count = sum(1 for s in sources if s["status"] == "watchlist")
        blocked_count = sum(1 for s in sources if s["status"] == "blocked")

        m1, m2, m3 = st.columns(3)
        m1.metric("Authenticated Outlets", auth_count)
        m2.metric("Watchlist Outlets", watch_count)
        m3.metric("Blocked / Quarantined", blocked_count)

        blocked_list = [s["outlet"] for s in sources if s["status"] == "blocked"]
        if blocked_list:
            st.warning(
                "Quarantined outlets (excluded from Sacred Timeline): "
                + ", ".join(blocked_list)
            )

        df_sources = pd.DataFrame(
            [
                {
                    "Outlet": s["outlet"],
                    "Status": s["status"].upper(),
                    "Trust Score": round(s["trust_score"], 3),
                    "Total Claims": s["total_claims"],
                    "Drift Incidents": s["drift_incidents"],
                    "Last Updated": str(s["last_updated"])[:19],
                }
                for s in sources
            ]
        )
        st.dataframe(df_sources, use_container_width=True)
        st.download_button(
            "Export Source Profiles (CSV)",
            data=df_sources.to_csv(index=False).encode("utf-8"),
            file_name="source_profiles.csv",
            mime="text/csv",
        )

        st.markdown("---")
        st.subheader("Manual Source Governance Override")
        ov_c1, ov_c2, ov_c3 = st.columns([2, 2, 1])
        with ov_c1:
            target_outlet = st.selectbox("Select outlet:", [s["outlet"] for s in sources])
        with ov_c2:
            target_status = st.selectbox("Set governance status:", ["authenticated", "watchlist", "blocked"])
        with ov_c3:
            st.markdown("<br/>", unsafe_allow_html=True)
            if st.button("Apply"):
                try:
                    resp = requests.post(
                        f"{API_URL}/sources/{target_outlet}/status",
                        json={"status": target_status},
                        headers=_auth_headers(api_key_input),
                        timeout=5,
                    )
                    resp.raise_for_status()
                    st.cache_data.clear()
                    st.success(f"Updated {target_outlet} -> {target_status.upper()}")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Update failed: {exc}")

# ── Tab 4: Alerts & System ─────────────────────────────────────────
with tab_alerts:
    st.subheader("Active Intelligence Alerts & System Overview")
    if not active_alerts:
        st.success("No active escalating entities or quarantined outlets.")
    else:
        df_alerts = pd.DataFrame(active_alerts)
        st.dataframe(df_alerts, use_container_width=True)

    if stats_data:
        st.markdown("---")
        st.subheader("Database & Pipeline Metrics")
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Raw Posts", stats_data.get("raw_posts", 0))
        s2.metric("Events", stats_data.get("events", 0))
        s3.metric("Entities", stats_data.get("entities", 0))
        s4.metric("Outlets", stats_data.get("sources", 0))

if auto_refresh:
    time.sleep(30)
    st.cache_data.clear()
    st.rerun()
