"""Streamlit Dashboard (Phase 8 + Narrative Drift & Source Quarantine Monitor)."""

import html
import os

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

with st.sidebar:
    st.header("Automation")
    p_status = None
    try:
        r_stat = requests.get(f"{API_URL}/pipeline/status", timeout=3)
        if r_stat.ok:
            p_status = r_stat.json()
    except Exception:
        p_status = None

    if p_status:
        st.caption(f"Pipeline state: `{p_status.get('state', 'unknown').upper()}`")

    c_run, c_ref = st.columns(2)
    with c_run:
        if st.button("Run Pipeline"):
            try:
                res = requests.post(f"{API_URL}/pipeline/run", timeout=5)
                res.raise_for_status()
                st.success("Pipeline triggered!")
            except Exception as exc:
                st.error(f"Trigger failed: {exc}")
    with c_ref:
        if st.button("Refresh"):
            st.cache_data.clear()
            st.rerun()
    st.markdown("---")


@st.cache_data(ttl=10)
def fetch_json(path: str):
    try:
        r = requests.get(f"{API_URL}{path}", timeout=10)
        r.raise_for_status()
        return r.json()
    except Exception as exc:
        st.error(f"Error fetching {path}: {exc}")
        return None


def format_badge(label: str, color_map: dict) -> str:
    color = color_map.get(label, color_map.get(label.lower(), "#9AA0AC"))
    safe_label = html.escape(label.upper())
    return f"<span style='color: {color}; font-weight: bold;'>{safe_label}</span>"


tab_events, tab_drift, tab_sources = st.tabs(
    ["Event Impact & Evidence", "Narrative Drift & Criticality", "Source Credibility & Quarantine"]
)

# ── Tab 1: Event Impact & Evidence ─────────────────────────────────
with tab_events:
    events = fetch_json("/events") or []
    if not events:
        st.info("No events found or API is down.")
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
                    st.dataframe(pd.DataFrame(table_data), use_container_width=True)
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
                        "Timestamp": pt["timestamp"],
                        "Sacred Timeline (Pruned)": pt["sacred_score"],
                        "Unpruned Raw Timeline": pt["raw_score"],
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

            df_chart = pd.DataFrame(chart_rows).set_index("Timestamp")
            st.line_chart(df_chart)

            st.subheader("Source Branches & Outlier Detection")
            if outlier_rows:
                st.dataframe(pd.DataFrame(outlier_rows), use_container_width=True)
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
                        timeout=5,
                    )
                    resp.raise_for_status()
                    st.cache_data.clear()
                    st.success(f"Updated {target_outlet} -> {target_status.upper()}")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Update failed: {exc}")
