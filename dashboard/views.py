"""UI rendering components for the four primary research dashboard sections."""

import html
from typing import Any, Callable, Dict, List, Mapping, Optional

import altair as alt
import pandas as pd
import streamlit as st

from dashboard.data_loader import (
    COLORS,
    IMPACT_LABELS,
    STATUS_COLORS,
    SYNTHETIC_REGIMES,
    build_ablation_comparison_rows,
    build_multiseed_regime_rows,
    build_narrative_consensus_summary,
    build_real_consensus_benchmark_rows,
    build_temporal_analysis_rows,
    resolve_plot_path,
)


def format_badge(label: str, color_map: Mapping[str, str]) -> str:
    """Render an inline HTML semantic badge."""
    color = color_map.get(label, color_map.get(label.lower(), "#9AA0AC"))
    safe_label = html.escape(label.upper())
    return (
        f"<span style='background-color: {color}; color: white; padding: 3px 8px; "
        f"border-radius: 4px; font-weight: 600; font-size: 0.85em;'>{safe_label}</span>"
    )


def build_event_entity_dot(event_id: Any, entities: List[Mapping[str, Any]]) -> str:
    """Build a Graphviz DOT graph linking an event node to impacted entities."""
    safe_eid = str(event_id).replace('"', '\\"')
    lines = [
        "digraph G {",
        '  rankdir="LR";',
        '  node [shape="box", style="rounded,filled", fontname="Arial"];',
        f'  "event_{safe_eid}" [label="Event: {safe_eid}", fillcolor="#1F2937", fontcolor="white"];',
    ]
    for ent in entities:
        eid = ent["entity_id"]
        cname = str(ent["canonical_name"]).replace('"', '\\"')
        lbl = str(ent.get("consensus_label", "neutral")).lower()
        fill = COLORS.get(lbl, "#9AA0AC")
        src_cnt = ent.get("num_sources", 0)
        lines.append(
            f'  "ent_{eid}" [label="{cname}\\n({lbl.upper()})", fillcolor="{fill}", fontcolor="white"];'
        )
        lines.append(
            f'  "event_{safe_eid}" -> "ent_{eid}" [label="{src_cnt} src"];'
        )
    lines.append("}")
    return "\n".join(lines)


def _render_provenance_banner(kind: str, text: str) -> None:
    if kind == "real":
        st.success(f"**REAL-WORLD OBSERVATION:** {text}")
    elif kind == "synthetic":
        st.warning(f"**CONTROLLED SYNTHETIC SIMULATION:** {text}")
    else:
        st.info(text)


# ────────────────────────────────────────────────────────────────────
# SECTION 1: EVENT INTELLIGENCE
# ────────────────────────────────────────────────────────────────────


def render_section1_event_intelligence(
    event_intel: Optional[Mapping[str, Any]],
    mode_label: str,
) -> None:
    """Render Section 1: Event Identification, Articles, Outlets, Entities & Evidence."""
    st.header("SECTION 1: EVENT INTELLIGENCE")
    _render_provenance_banner(
        "real",
        "All articles, URLs, outlet names, timestamps, and Hindi/code-mixed texts in this section are real news observations. "
        "Extracted entities and reported-impact labels represent outlet framing or pipeline outputs—never factual ground truth.",
    )

    if not event_intel:
        st.info("No event data available for the selected source/filters.")
        return

    st.caption(f"Provenance: `{event_intel['provenance']}` | Active Mode: `{mode_label}`")
    st.subheader(event_intel.get("title", f"Event {event_intel.get('event_id')}"))

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Event ID", str(event_intel.get("event_id", "-")))
    m2.metric("Related Articles", int(event_intel.get("num_articles", 0)))
    m3.metric("Participating Outlets", len(event_intel.get("outlets", [])))
    m4.metric("Extracted Entities", len(event_intel.get("entity_nodes", [])))

    st.caption(
        f"Domain / Scope: **{event_intel.get('domain', 'General News')}** | "
        f"Window: `{event_intel.get('earliest_timestamp', 'N/A')}` to `{event_intel.get('latest_timestamp', 'N/A')}`"
    )

    # Participating News Outlets & Extracted Entities
    col_out, col_ent = st.columns(2)
    with col_out:
        st.subheader("News Outlets")
        outlets = event_intel.get("outlets", [])
        if outlets:
            st.markdown(", ".join(f"`{o}`" for o in outlets))
        if event_intel.get("missing_sources"):
            st.caption(
                "**Missing Major Outlets (Not Collected):** "
                + ", ".join(event_intel["missing_sources"])
            )
        if event_intel.get("collection_limitations"):
            st.caption(f"**Collection Note:** {event_intel['collection_limitations']}")

    with col_ent:
        st.subheader("Extracted Entities")
        entities = event_intel.get("entity_nodes", [])
        if not entities:
            st.info("No target entities found for this event.")
        else:
            badge_html = []
            for e in entities:
                bg = "#2F9E8F" if e.get("in_dictionary", True) else "#6B7280"
                tag = "Dict" if e.get("in_dictionary", True) else "OOV"
                badge_html.append(
                    f"<span style='background-color: {bg}; color: white; padding: 4px 8px; "
                    f"border-radius: 4px; margin: 2px 6px 6px 0; display: inline-block;'>"
                    f"{html.escape(str(e['canonical_name']))} ({tag})"
                    f"</span>"
                )
            st.markdown(" ".join(badge_html), unsafe_allow_html=True)

    if event_intel.get("entity_nodes"):
        with st.expander("Event–Entity Relationship Graph", expanded=False):
            st.graphviz_chart(build_event_entity_dot(event_intel["event_id"], event_intel["entity_nodes"]))

    st.markdown("---")
    st.subheader("Related Articles")
    article_rows = event_intel.get("article_rows", [])
    if article_rows:
        df_articles = pd.DataFrame(article_rows)
        display_cols = [c for c in df_articles.columns if c != "Cleaned Text"]
        st.dataframe(df_articles[display_cols], width="stretch")
        with st.expander("Inspect Full Cleaned Article Texts", expanded=False):
            for row in article_rows:
                id_val = row.get("Short ID") or row.get("Record ID") or "article"
                st.markdown(f"**[{id_val}] {row.get('Outlet', '')}** (`{row.get('Published At', '')}`)")
                if row.get("URL"):
                    st.caption(row["URL"])
                st.write(row.get("Cleaned Text", ""))
                st.markdown("---")
    else:
        st.info("No articles linked to this event.")

    st.subheader("Supporting Evidence Sentences")
    evidence_rows = event_intel.get("evidence_rows", [])
    if evidence_rows:
        df_ev = pd.DataFrame(evidence_rows)
        st.dataframe(df_ev, width="stretch")
        st.download_button(
            "Export Evidence Table (CSV)",
            data=df_ev.to_csv(index=False).encode("utf-8"),
            file_name=f"{event_intel.get('event_id', 'event')}_evidence.csv",
            mime="text/csv",
        )
    else:
        st.info("No sentence-level evidence rows extracted for this event.")


# ────────────────────────────────────────────────────────────────────
# SECTION 2: NARRATIVE CONSENSUS
# ────────────────────────────────────────────────────────────────────


def render_section2_narrative_consensus(
    case_study: Optional[Mapping[str, Any]],
    live_consensus_data: Optional[Mapping[str, Any]] = None,
) -> None:
    """Render Section 2: Label Distributions, Outlet Reporting, Entropy & Outlier Analysis."""
    st.header("SECTION 2: NARRATIVE CONSENSUS")
    _render_provenance_banner(
        "real",
        "Narrative consensus measures agreement and disagreement across real collected news outlets. "
        "High disagreement entropy indicates competing media narratives—not misinformation.",
    )

    if case_study is not None:
        summary = build_narrative_consensus_summary(case_study)
        comp_rows = summary["entity_comparison_rows"]
        dist_long = summary["distribution_long"]
        outlet_rows = summary["outlet_rows"]
        outlier_rows = summary["outlier_branch_rows"]
        minority_list = summary["minority_evidence"]
    elif live_consensus_data is not None:
        # Adapt FastAPI /events/{id}/impacts payload to unified summary structure
        entities = live_consensus_data.get("entities", [])
        comp_rows = []
        outlet_acc: Dict[str, Dict[str, int]] = {}
        outlier_rows = []
        dist_counts = {lbl: 0 for lbl in IMPACT_LABELS}
        cons_counts = {lbl: 0 for lbl in IMPACT_LABELS}
        for ent in entities:
            clbl = str(ent.get("consensus_label", "neutral")).lower()
            cons_counts[clbl] = cons_counts.get(clbl, 0) + 1
            comp_rows.append(
                {
                    "Entity": ent["canonical_name"],
                    "Raw Articles": len(ent.get("sources", [])),
                    "Collapsed Outlets": int(ent.get("num_sources", 0)),
                    "Sacred Consensus": clbl.upper(),
                    "Sacred Score": round(float(ent.get("sacred_score", 0.0)), 4) if "sacred_score" in ent else "See Drift",
                    "Sacred Disagreement Entropy": round(float(ent.get("disagreement_score", 0.0)), 4),
                    "Unweighted Consensus": "-",
                    "Unweighted Score": "-",
                    "Unweighted Disagreement": "-",
                    "Divergence Note": "Live API",
                }
            )
            for s in ent.get("sources", []):
                o = s.get("outlet", "unknown")
                sl = str(s.get("impact_label", "neutral")).lower()
                dist_counts[sl] = dist_counts.get(sl, 0) + 1
                outlet_acc.setdefault(o, {lbl: 0 for lbl in IMPACT_LABELS})[sl] = outlet_acc.setdefault(o, {}).get(sl, 0) + 1
                outlier_rows.append(
                    {
                        "Entity": ent["canonical_name"],
                        "Outlet": o,
                        "Reported Impact": sl.upper(),
                        "Confidence": round(float(s.get("confidence", 0.0)), 3),
                        "Evidence Sentence": s.get("evidence_sentence", ""),
                    }
                )
        dist_long = [
            {"Distribution": "Outlet Article Claims", "Label": lbl, "Count": dist_counts[lbl]}
            for lbl in IMPACT_LABELS
        ] + [
            {"Distribution": "Sacred Consensus (Entities)", "Label": lbl, "Count": cons_counts[lbl]}
            for lbl in IMPACT_LABELS
        ]
        outlet_rows = [
            {
                "Outlet": o,
                "Positive": c.get("positive", 0),
                "Negative": c.get("negative", 0),
                "Neutral": c.get("neutral", 0),
                "Mixed": c.get("mixed", 0),
                "Total Claims": sum(c.values()),
            }
            for o, c in sorted(outlet_acc.items())
        ]
        minority_list = []
    else:
        st.info(
            "Narrative consensus requires entity-level impact labels. Select **Real-World Case Studies** "
            "or **Live Production FastAPI Pipeline** in the sidebar to inspect label distributions and disagreement entropy."
        )
        return

    # 1. Polarity Distributions (Positive / Negative / Neutral / Mixed)
    st.subheader("Positive, Negative, Neutral & Mixed Distributions")
    df_dist = pd.DataFrame(dist_long)
    tot_claims = sum(r["Count"] for r in dist_long if r["Distribution"] == "Outlet Article Claims")
    c_pos, c_neg, c_neu, c_mix = st.columns(4)
    for col, lbl in zip((c_pos, c_neg, c_neu, c_mix), IMPACT_LABELS):
        claim_cnt = sum(r["Count"] for r in dist_long if r["Distribution"] == "Outlet Article Claims" and r["Label"] == lbl)
        cons_cnt = sum(r["Count"] for r in dist_long if r["Distribution"] == "Sacred Consensus (Entities)" and r["Label"] == lbl)
        pct = (100.0 * claim_cnt / tot_claims) if tot_claims else 0.0
        col.metric(f"{lbl.title()} Claims", f"{claim_cnt} ({pct:.0f}%)", f"{cons_cnt} SC entities")

    if not df_dist.empty:
        chart_dist = (
            alt.Chart(df_dist)
            .mark_bar()
            .encode(
                x=alt.X("Distribution:N", title="Aggregation Level"),
                y=alt.Y("Count:Q", title="Count"),
                xOffset="Label:N",
                color=alt.Color(
                    "Label:N",
                    scale=alt.Scale(domain=list(IMPACT_LABELS), range=[COLORS[k] for k in IMPACT_LABELS]),
                ),
                tooltip=["Distribution", "Label", "Count"],
            )
            .properties(height=280)
        )
        st.altair_chart(chart_dist, width="stretch")

    # 2. Entity Consensus Scores & Disagreement Entropy
    st.subheader("Entity Consensus Scores & Disagreement Entropy")
    if comp_rows:
        df_comp = pd.DataFrame(comp_rows)
        st.dataframe(df_comp, width="stretch")

        # Entropy progress cards (up to 4 per row cleanly)
        for start in range(0, len(comp_rows), 4):
            row_chunk = comp_rows[start : start + 4]
            cols = st.columns(len(row_chunk))
            for idx, er in enumerate(row_chunk):
                with cols[idx]:
                    st.markdown(f"**{html.escape(str(er['Entity']))}**")
                    badge = format_badge(str(er["Sacred Consensus"]), COLORS)
                    st.markdown(f"Sacred: {badge}", unsafe_allow_html=True)
                    ent_val = float(er["Sacred Disagreement Entropy"])
                    st.caption(f"Score: `{er['Sacred Score']}` | Entropy: `{ent_val:.3f}` | Outlets: `{er['Collapsed Outlets']}`")
                    st.progress(min(max(ent_val, 0.0), 1.0))

    st.markdown("---")
    # 3. Outlet-Wise Reporting
    st.subheader("Outlet-Wise Reporting Breakdown")
    if outlet_rows:
        df_out = pd.DataFrame(outlet_rows)
        c_tbl, c_plt = st.columns([1.2, 1.0])
        with c_tbl:
            st.dataframe(df_out, width="stretch")
        with c_plt:
            melt_out = df_out.melt(
                id_vars=["Outlet"],
                value_vars=["Positive", "Negative", "Neutral", "Mixed"],
                var_name="Label",
                value_name="Claims",
            )
            melt_out["LabelLower"] = melt_out["Label"].str.lower()
            out_chart = (
                alt.Chart(melt_out)
                .mark_bar()
                .encode(
                    y=alt.Y("Outlet:N", sort="-x"),
                    x=alt.X("Claims:Q", stack="zero"),
                    color=alt.Color(
                        "LabelLower:N",
                        title="Label",
                        scale=alt.Scale(domain=list(IMPACT_LABELS), range=[COLORS[k] for k in IMPACT_LABELS]),
                    ),
                    tooltip=["Outlet", "Label", "Claims"],
                )
                .properties(height=240)
            )
            st.altair_chart(out_chart, width="stretch")

    # 4. Outlier & Contradictory Minority Analysis
    st.subheader("Outlier Branch & Preserved Minority Analysis")
    if outlier_rows:
        df_outlier = pd.DataFrame(outlier_rows)
        if "Outlier Branch?" in df_outlier.columns:
            flagged_cnt = int((df_outlier["Outlier Branch?"] == "YES").sum())
            st.caption(
                f"Flagged outlier claims (`branch_deviation >= 0.85` with >=2 independent outlets): "
                f"**{flagged_cnt} / {len(df_outlier)}**."
            )
        st.dataframe(df_outlier, width="stretch")

    if minority_list:
        with st.expander(f"Preserved Minority & Contradictory Evidence ({len(minority_list)} items)", expanded=True):
            for item in minority_list:
                st.markdown(
                    f"- **{item['entity']}** | `{item['outlet']}` (`{item.get('short_id', '')}`): "
                    f"Reported **{str(item['minority_reported']).upper()}** vs Majority "
                    f"**{str(item['majority_reported']).upper()}** — _{item.get('evidence_sentence', '')}_"
                )


# ────────────────────────────────────────────────────────────────────
# SECTION 3: TEMPORAL ANALYSIS
# ────────────────────────────────────────────────────────────────────


def render_section3_temporal_analysis(
    case_study: Optional[Mapping[str, Any]],
    global_trust_trajectory: Optional[Mapping[str, Any]] = None,
    live_sources: Optional[List[Mapping[str, Any]]] = None,
    live_drift: Optional[Mapping[str, Any]] = None,
    live_api_override_fn: Optional[Callable[[str, str], None]] = None,
) -> None:
    """Render Section 3: Narrative Evolution, Trust Evolution, SCI & Sacred vs Unweighted."""
    st.header("SECTION 3: TEMPORAL ANALYSIS")
    _render_provenance_banner(
        "real",
        "Chronological evolution computed on real dated Hindi/code-mixed articles (Dec 7–10 event streams). "
        "Note that trust evolution starts from neutral cold-start prior tau=0.50 across the 3-event sequence.",
    )

    if case_study is not None:
        temp = build_temporal_analysis_rows(case_study, global_trust_trajectory)
        final_sci = temp["final_sci"]
        sci_val = float(final_sci.get("score", 0.0))
        sci_status = str(final_sci.get("status", "STABLE"))

        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric("Final Criticality Index (SCI)", f"{sci_val:.4f}")
            st.progress(min(max(sci_val, 0.0), 1.0))
        with c2:
            st.markdown(f"**Situation Status:** {format_badge(sci_status, STATUS_COLORS)}", unsafe_allow_html=True)
            st.caption("SCI combines Severity (0.35), Drift Velocity (0.25), Persistence (0.20), Controversiality (0.20).")
        with c3:
            last_row = temp["sci_rows"][-1] if temp["sci_rows"] else {}
            st.metric(
                "Final Sacred vs Unweighted Gap",
                f"{float(last_row.get('Sacred Score', 0)) - float(last_row.get('Unweighted Score', 0)):+.4f}",
                f"SC={last_row.get('Sacred Label', '-')} | UW={last_row.get('Unweighted Label', '-')}",
            )

        st.subheader("Narrative Evolution: Sacred Consensus vs. Unweighted Aggregation")
        df_scores = pd.DataFrame(temp["score_long"])
        if not df_scores.empty:
            chart_scores = (
                alt.Chart(df_scores)
                .mark_line(point=True)
                .encode(
                    x=alt.X("Step:O", title="Chronological Arrival Step"),
                    y=alt.Y("Signed Score:Q", scale=alt.Scale(domain=[-1.05, 1.05])),
                    color=alt.Color(
                        "Method:N",
                        scale=alt.Scale(
                            domain=["Sacred Consensus", "Unweighted Aggregation"],
                            range=["#2E9E5B", "#E0654F"],
                        ),
                    ),
                    tooltip=["Step", "Timestamp", "Outlet", "Method", "Label", "Signed Score"],
                )
                .properties(height=280)
                .interactive()
            )
            st.altair_chart(chart_scores, width="stretch")

        col_dis, col_sci = st.columns(2)
        with col_dis:
            st.subheader("Disagreement Entropy Over Time")
            df_dis = pd.DataFrame(temp["disagreement_long"])
            if not df_dis.empty:
                ch_dis = (
                    alt.Chart(df_dis)
                    .mark_line(point=True)
                    .encode(
                        x="Step:O",
                        y=alt.Y("Disagreement Entropy:Q", scale=alt.Scale(domain=[0.0, 1.05])),
                        color="Method:N",
                        tooltip=["Step", "Outlet", "Method", "Disagreement Entropy"],
                    )
                    .properties(height=240)
                )
                st.altair_chart(ch_dis, width="stretch")

        with col_sci:
            st.subheader("Criticality Index (SCI) Progression")
            df_sci = pd.DataFrame(temp["sci_rows"])
            if not df_sci.empty:
                ch_sci = (
                    alt.Chart(df_sci)
                    .mark_line(point=True, color="#E0A83F")
                    .encode(
                        x="Step:O",
                        y=alt.Y("SCI Score:Q", scale=alt.Scale(domain=[0.0, 1.05])),
                        tooltip=["Step", "Timestamp", "Outlet", "SCI Score", "SCI Status", "Sacred Label"],
                    )
                    .properties(height=240)
                )
                st.altair_chart(ch_sci, width="stretch")

        with st.expander("Step-by-Step Timeline Data Table", expanded=False):
            st.dataframe(pd.DataFrame(temp["sci_rows"]), width="stretch")

        st.markdown("---")
        st.subheader("Source Trust Evolution")
        col_tr_tbl, col_tr_plt = st.columns([1.0, 1.2])
        with col_tr_tbl:
            st.markdown("**Within-Event Trust Update (`EMA alpha = 0.15`)**")
            st.dataframe(pd.DataFrame(temp["outlet_trust_rows"]), width="stretch")
        with col_tr_plt:
            st.markdown("**Global Cross-Event Source Trust Trajectory**")
            df_gtr = pd.DataFrame(temp["global_trust_long"])
            if not df_gtr.empty:
                ch_tr = (
                    alt.Chart(df_gtr)
                    .mark_line(point=True)
                    .encode(
                        x=alt.X("Phase:N", sort=["Init", "After Event 1", "After Event 2", "After Event 3"]),
                        y=alt.Y("Trust Score:Q", scale=alt.Scale(domain=[0.35, 0.75])),
                        color="Outlet:N",
                        tooltip=["Outlet", "Phase", "Trust Score"],
                    )
                    .properties(height=260)
                )
                st.altair_chart(ch_tr, width="stretch")

    elif live_drift and live_drift.get("timeline"):
        st.subheader("Live Entity Narrative Drift & Criticality (API)")
        c1, c2, c3 = st.columns(3)
        crit_score = float(live_drift["criticality_score"])
        c1.markdown(f"**Status:** {format_badge(live_drift['criticality_status'], STATUS_COLORS)}", unsafe_allow_html=True)
        c1.progress(min(max(crit_score, 0.0), 1.0))
        c2.metric("Latest Narrative Drift", f"{live_drift['latest_drift']:+.2f}")
        c3.metric("Outlier Branches Flagged", int(live_drift["outlier_count"]))

        chart_rows = []
        for pt in live_drift["timeline"]:
            ts = pd.to_datetime(pt["timestamp"])
            chart_rows.append({"Timestamp": ts, "Method": "Sacred Consensus", "Score": pt["sacred_score"], "Consensus": pt["consensus_label"]})
            chart_rows.append({"Timestamp": ts, "Method": "Unweighted Aggregation", "Score": pt["raw_score"], "Consensus": pt["consensus_label"]})
        ch = (
            alt.Chart(pd.DataFrame(chart_rows))
            .mark_line(point=True)
            .encode(x="Timestamp:T", y=alt.Y("Score:Q", scale=alt.Scale(domain=[-1.05, 1.05])), color="Method:N")
            .interactive()
        )
        st.altair_chart(ch, width="stretch")
    else:
        st.info("Temporal evolution & trust charts are available in **Real-World Case Studies** or **Live Pipeline API** mode.")

    if live_sources is not None:
        st.markdown("---")
        st.subheader("Live Source Credibility & Manual Governance Override")
        df_src = pd.DataFrame(live_sources)
        st.dataframe(df_src, width="stretch")
        if live_api_override_fn and live_sources:
            oc1, oc2, oc3 = st.columns([2, 2, 1])
            with oc1:
                tgt_o = st.selectbox("Select outlet:", [s["outlet"] for s in live_sources], key="live_ov_outlet")
            with oc2:
                tgt_s = st.selectbox("Set status:", ["authenticated", "watchlist", "blocked"], key="live_ov_status")
            with oc3:
                st.markdown("<br/>", unsafe_allow_html=True)
                if st.button("Apply Override"):
                    live_api_override_fn(tgt_o, tgt_s)


# ────────────────────────────────────────────────────────────────────
# SECTION 4: RESEARCH BENCHMARKING
# ────────────────────────────────────────────────────────────────────


def render_section4_research_benchmarking(
    artifacts: Mapping[str, Any],
    dataset_meta: Mapping[str, Any],
) -> None:
    """Render Section 4: Baselines, Adversarial Robustness, Ablations, Upstream Models & CIs."""
    st.header("SECTION 4: RESEARCH BENCHMARKING")
    _render_provenance_banner(
        "synthetic",
        "Strict Real-World vs. Synthetic Separation: Real-world benchmarks (24 curated consensus events, "
        "46-article clustering test set, 28-article entity benchmark, 28-pair impact test set, 12-event error propagation) "
        "are clearly separated below from controlled synthetic multi-regime/adversarial/ablation suites. No metrics are hardcoded.",
    )

    sv = artifacts.get("statistical_validation") or {}
    repro = sv.get("reproducibility_manifest", {})
    stats_rep = dataset_meta.get("statistics_report") or {}

    if repro or stats_rep:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Multi-Seed Runs (K)", len(repro.get("multi_seed_list", [])) or "N/A")
        c2.metric("Bootstrap Resamples", repro.get("bootstrap_resamples", "N/A"))
        kept_cnt = stats_rep.get("corpus_totals", {}).get("kept_hindi_and_codemixed", "N/A")
        c3.metric("Real Kept Corpus Articles", kept_cnt)
        ev_cnt = stats_rep.get("event_distribution", {}).get("multi_article_events", "N/A")
        c4.metric("Real Multi-Article Events", ev_cnt)
        if repro:
            st.caption(
                f"Reproducibility: Python `{repro.get('python_version')}` | NumPy `{repro.get('numpy_version')}` | "
                f"Correction: `{repro.get('family_wise_correction')}` | Seeds: `{repro.get('multi_seed_list')}`"
            )

    sub_base, sub_adv, sub_abl, sub_mod, sub_stat = st.tabs(
        [
            "1. Baselines Comparison",
            "2. Adversarial Robustness (Synthetic)",
            "3. Ablation & Sensitivity",
            "4. Upstream Models & Error Cascade",
            "5. Statistical CIs & Insignificant Findings",
        ]
    )

    # ── Subtab 1: Sacred Consensus vs Baselines ──
    with sub_base:
        st.subheader("A. Real & Curated Multi-Outlet Consensus Benchmark (`N = 24` Events)")
        _render_provenance_banner("real", "Evaluated on `research/datasets/consensus_real_curated.json` with paired McNemar & event bootstrap tests.")
        real_rows = build_real_consensus_benchmark_rows(artifacts)
        if real_rows:
            df_real = pd.DataFrame(real_rows)
            st.dataframe(df_real, width="stretch")
            ch_real = (
                alt.Chart(df_real)
                .mark_bar(color="#2F9E8F")
                .encode(
                    x=alt.X("Method:N", sort="-y"),
                    y=alt.Y("Accuracy:Q", scale=alt.Scale(domain=[0, 1.05])),
                    tooltip=["Method", "Accuracy", "Macro-F1", "ECE", "Brier Score", "Holm Adj p"],
                )
                .properties(height=250)
            )
            st.altair_chart(ch_real, width="stretch")

        st.markdown("---")
        st.subheader("B. Controlled Multi-Regime Stress Suite (`K = 10` Seeds Unless Noted)")
        _render_provenance_banner("synthetic", "Synthetic multi-source streams isolating specific threat regimes.")
        selected_regime = st.selectbox("Select evaluation regime:", list(SYNTHETIC_REGIMES), key="bench_regime")
        reg_rows = build_multiseed_regime_rows(artifacts, selected_regime)
        if reg_rows:
            st.dataframe(pd.DataFrame(reg_rows), width="stretch")

        cb = artifacts.get("consensus_benchmark") or {}
        for plot_ref in cb.get("plots", []):
            pp = resolve_plot_path(plot_ref)
            if pp and "overall" in pp.name:
                st.image(str(pp), caption=pp.name, width="stretch")

    # ── Subtab 2: Adversarial Robustness ──
    with sub_adv:
        adv = artifacts.get("adversarial_eval") or {}
        _render_provenance_banner("synthetic", adv.get("disclaimer", "Controlled synthetic experiments only."))
        scen_map = adv.get("scenario_results", {})
        if scen_map:
            chosen_scen = st.selectbox("Select adversarial scenario:", list(scen_map.keys()), key="adv_scen")
            s_rows = [
                {
                    "Method": m,
                    "Accuracy Mean": round(float(d.get("accuracy_mean", 0.0)), 4),
                    "Accuracy Std": round(float(d.get("accuracy_std", 0.0)), 4),
                    "Macro-F1": round(float(d.get("macro_f1_mean", 0.0)), 4),
                    "Stress Acc": round(float(d.get("stress_acc_mean", 0.0)), 4),
                    "Signed MAE": round(float(d.get("signed_mae_mean", 0.0)), 4),
                    "ECE": round(float(d.get("ece_mean", 0.0)), 4),
                }
                for m, d in scen_map[chosen_scen].items()
            ]
            st.dataframe(pd.DataFrame(s_rows), width="stretch")

        sweeps = adv.get("sweep_results", {})
        if sweeps:
            chosen_sw = st.selectbox("Inspect parameter sweep curve:", list(sweeps.keys()), key="adv_sweep")
            sw_rows = []
            for param_val, method_dict in sweeps[chosen_sw].items():
                for m, md in method_dict.items():
                    sw_rows.append(
                        {
                            "Parameter Level": float(param_val),
                            "Method": m,
                            "Accuracy": float(md.get("accuracy_mean", 0.0)),
                            "Macro-F1": float(md.get("macro_f1_mean", 0.0)),
                        }
                    )
            ch_sw = (
                alt.Chart(pd.DataFrame(sw_rows))
                .mark_line(point=True)
                .encode(
                    x=alt.X("Parameter Level:Q", title=chosen_sw),
                    y=alt.Y("Accuracy:Q", scale=alt.Scale(domain=[0.0, 1.05])),
                    color="Method:N",
                    tooltip=["Parameter Level", "Method", "Accuracy", "Macro-F1"],
                )
                .properties(height=280)
            )
            st.altair_chart(ch_sw, width="stretch")

        if adv.get("plots"):
            with st.expander("Saved Adversarial Evaluation Plots", expanded=False):
                for plot_ref in adv["plots"]:
                    pp = resolve_plot_path(plot_ref)
                    if pp:
                        st.image(str(pp), caption=pp.name, width="stretch")

    # ── Subtab 3: Ablation & Sensitivity ──
    with sub_abl:
        abl = artifacts.get("ablation_sensitivity") or {}
        _render_provenance_banner(
            "synthetic",
            f"Disjoint validation seeds `{abl.get('validation_seeds')}` used for hyperparameter selection; "
            f"held-out seeds `{abl.get('test_seeds')}` and 10-seed audit used for ablation evaluation.",
        )
        abl_rows = build_ablation_comparison_rows(artifacts)
        if abl_rows:
            st.subheader("Leave-One-Out Component Ablations")
            st.dataframe(pd.DataFrame(abl_rows), width="stretch")

        sens = abl.get("sensitivity_validation_only", {})
        if sens:
            st.subheader("Hyperparameter Sensitivity Curves (Validation Seeds Only)")
            sel_hp = st.selectbox("Select hyperparameter:", list(sens.keys()), key="abl_hp")
            df_hp = pd.DataFrame(sens[sel_hp])
            st.dataframe(df_hp, width="stretch")
            if "value" in df_hp.columns and "accuracy_mean" in df_hp.columns:
                ch_hp = (
                    alt.Chart(df_hp)
                    .mark_line(point=True, color="#2F9E8F")
                    .encode(
                        x=alt.X("value:Q", title=sel_hp),
                        y=alt.Y("accuracy_mean:Q", title="Validation Accuracy", scale=alt.Scale(domain=[0.4, 1.05])),
                        tooltip=list(df_hp.columns),
                    )
                    .properties(height=240)
                )
                st.altair_chart(ch_hp, width="stretch")

        sci_test = abl.get("sci_heldout_test_results", {})
        if sci_test:
            st.subheader(f"SCI Weight Comparison (Held-Out Test; Best on Validation: `{abl.get('sci_best_on_validation')}`)")
            sci_rows = [{"Config": k, **v} for k, v in sci_test.items()]
            st.dataframe(pd.DataFrame(sci_rows), width="stretch")

    # ── Subtab 4: Upstream Models & Error Propagation ──
    with sub_mod:
        m_cl, m_ent, m_imp, m_ep = st.tabs(
            ["Event Clustering", "Entity Extraction & Resolution", "Impact Classification", "Error Propagation (A–E)"]
        )
        with m_cl:
            cl = artifacts.get("clustering_benchmark") or {}
            _render_provenance_banner("real", f"Dataset: {cl.get('dataset')} | Skipped dense encoders: {list((cl.get('skipped_encoders') or {}).keys())}")
            t_res = cl.get("test_results", {})
            st.dataframe(pd.DataFrame([{"Method": k, **v} for k, v in t_res.items()]), width="stretch")
            if cl.get("temporal_ablation_full_gold"):
                st.subheader("Temporal Window Ablation")
                st.dataframe(pd.DataFrame([{"Mode": k, **v} for k, v in cl["temporal_ablation_full_gold"].items()]), width="stretch")

        with m_ent:
            eb = artifacts.get("entity_benchmark") or {}
            _render_provenance_banner("real", f"Dataset: {eb.get('dataset')} | Skipped HuggingFace NER: {list((eb.get('skipped_models') or {}).keys())}")
            live_r = eb.get("live_results", {})
            rows_e = [
                {
                    "System": k,
                    "Micro-P": v["micro"]["precision"],
                    "Micro-R": v["micro"]["recall"],
                    "Micro-F1": v["micro"]["f1"],
                    "Macro-F1": v["macro_f1"],
                    "Resolution Acc": v["entity_resolution_accuracy"],
                    "OOV Coverage": v["oov_coverage"],
                }
                for k, v in live_r.items()
            ]
            st.dataframe(pd.DataFrame(rows_e), width="stretch")

        with m_imp:
            ib = artifacts.get("impact_benchmark") or {}
            _render_provenance_banner("real", f"Dataset: {ib.get('dataset')} | Skipped neural/LLM models: {list((ib.get('skipped_models') or {}).keys())}")
            t_imp = ib.get("test_results", {})
            rows_i = [
                {
                    "Model": k,
                    "Accuracy": v["accuracy"],
                    "Macro-F1": v["macro_f1"],
                    "ECE": v["ece"],
                    "Brier Score": v["brier_score"],
                }
                for k, v in t_imp.items()
            ]
            st.dataframe(pd.DataFrame(rows_i), width="stretch")

        with m_ep:
            ep = artifacts.get("error_propagation") or {}
            _render_provenance_banner("real", ep.get("oracle_substitution_notice", "Oracle conditions A-D vs full predicted E."))
            conds = ep.get("condition_results", {})
            rows_ep = [
                {
                    "Condition": k,
                    "Exact Hits": f"{v['exact_hits']}/{v['num_gold_targets']}",
                    "E2E Precision": v["e2e_precision"],
                    "E2E Recall": v["e2e_recall"],
                    "E2E F1": v["e2e_f1"],
                    "Trust MAE vs Oracle": v["trust_mae_vs_oracle_A"],
                }
                for k, v in conds.items()
            ]
            st.dataframe(pd.DataFrame(rows_ep), width="stretch")
            if ep.get("cascading_failure_traces"):
                st.subheader("Cascading Failure Trace Examples")
                st.dataframe(pd.DataFrame(ep["cascading_failure_traces"]), width="stretch")

    # ── Subtab 5: Statistical Confidence Intervals & Insignificant Findings ──
    with sub_stat:
        st.subheader("Clustered Bootstrap Confidence Intervals & Exact Tests")
        if not sv:
            st.info("Run `python -m research.experiments.statistical_audit` to generate statistical results.")
            return

        ci_rows: List[Dict[str, Any]] = []
        cl_aud = sv.get("clustering_event_clustered", {})
        for ck in ("incremental_adaptive_vs_umap_hdbscan_bcubed_f1", "incremental_adaptive_vs_agglomerative_bcubed_f1"):
            if ck in cl_aud:
                v = cl_aud[ck]
                ci_rows.append(
                    {
                        "Comparison": f"Clustering: {ck}",
                        "Cluster Unit": f"{v['num_independent_clusters']} events",
                        "Delta": v["obs_delta"],
                        "95% Clustered Boot CI": str(v["delta_ci_95"]),
                        "Raw p": v["bootstrap_p_value"],
                        "Holm Adj p": v["holm"]["holm_adjusted_p"],
                        "Sig?": "YES" if v["holm"]["significant_0_05"] else "no",
                    }
                )
        ei_aud = sv.get("entities_and_impact_clustered", {})
        if "entity_extraction" in ei_aud:
            eb = ei_aud["entity_extraction"]["dict_guarded_vs_unguarded_f1_boot"]
            em = ei_aud["entity_extraction"]["zero_fp_doc_mcnemar"]
            ci_rows.append(
                {
                    "Comparison": "Entities: Dict Guarded vs Unguarded (Micro-F1)",
                    "Cluster Unit": f"{eb['num_independent_clusters']} articles",
                    "Delta": eb["obs_delta"],
                    "95% Clustered Boot CI": str(eb["delta_ci_95"]),
                    "Raw p": em["exact_p_value"],
                    "Holm Adj p": em["exact_p_value"],
                    "Sig?": "YES" if em["exact_p_value"] < 0.05 else "no",
                }
            )
        for nm, v in ei_aud.get("impact_classification", {}).get("comparisons", {}).items():
            bt = v["article_clustered_bootstrap_macro_f1"]
            ci_rows.append(
                {
                    "Comparison": f"Impact: {nm}",
                    "Cluster Unit": f"{bt['num_independent_clusters']} article clusters",
                    "Delta": bt["obs_delta"],
                    "95% Clustered Boot CI": str(bt["delta_ci_95"]),
                    "Raw p": bt["bootstrap_p_value"],
                    "Holm Adj p": v["holm_clustered"]["holm_adjusted_p"],
                    "Sig?": "YES" if v["holm_clustered"]["significant_0_05"] else "no",
                }
            )
        for cond, v in sv.get("error_propagation_event_clustered", {}).get("oracle_A_vs_conditions", {}).items():
            bt = v["event_clustered_recall_boot"]
            ci_rows.append(
                {
                    "Comparison": f"Error Propagation: A_oracle vs {cond}",
                    "Cluster Unit": f"{bt['num_independent_clusters']} events",
                    "Delta": bt["obs_delta"],
                    "95% Clustered Boot CI": str(bt["delta_ci_95"]),
                    "Raw p": bt["bootstrap_p_value"],
                    "Holm Adj p": v["holm_clustered"]["holm_adjusted_p"],
                    "Sig?": "YES" if v["holm_clustered"]["significant_0_05"] else "no",
                }
            )

        if ci_rows:
            st.dataframe(pd.DataFrame(ci_rows), width="stretch")

        st.subheader("Explicitly Identified Statistically Insignificant / Underpowered Findings")
        insig = sv.get("statistically_insignificant_findings", [])
        st.caption(f"Total flagged non-significant comparisons (after Holm–Bonferroni correction): **{len(insig)}**")
        for item in insig:
            st.markdown(f"- {item}")
