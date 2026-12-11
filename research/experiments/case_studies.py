"""Real-world multi-outlet Hindi OSINT case study framework.

Analyzes 3 real collected Hindi/code-mixed events (`ev_modi_tour`, `ev_fed_market`, `ev_bhullar`)
end-to-end:
1. Article loading & outlet identification (`normalize_outlet_identity`)
2. Dictionary + audited OOV entity extraction
3. Entity-conditioned reported-impact classification + verbatim evidence extraction
4. Chronological Sacred Consensus vs. Unweighted Aggregation timelines
5. Narrative disagreement over time
6. Source trust evolution across chronological reporting
7. Situation Criticality Index (SCI) calculation
8. Minority & contradictory evidence preservation
9. Missing sources & collection limitations documentation

Usage:
    python -m research.experiments.case_studies
"""

import argparse
import json
import os
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from consensus.aggregate import (
    DEFAULT_TRUST,
    aggregate_event_consensus,
    classify_source_status,
    collapse_outlet_claims,
    compute_consensus,
    compute_disagreement,
    compute_narrative_drift,
    compute_sacred_consensus,
    compute_situation_criticality,
    compute_syndication_factors,
    signed_impact,
)
from entities.extract import DICT_FILE, compile_alias_matcher, extract_dict_entities_from_text
from impact.evidence import extract_entity_context
from ingestion.common import normalize_outlet_identity
from research.experiments.benchmark_entities import load_dictionary_index
from research.experiments.benchmark_impact import predict_lexicon_rule

DEFAULT_CORPUS_PATH = os.path.join("research", "datasets", "case_studies_corpus.json")
RESULTS_DIR = Path("research") / "results"


def _parse_ts(raw: Optional[str]) -> datetime:
    if not raw:
        return datetime(2026, 12, 1)
    return datetime.fromisoformat(raw.replace("Z", "+00:00")).replace(tzinfo=None)


def analyze_case_study_event(
    event_data: Mapping[str, Any],
    trust_state: Dict[str, Dict[str, Any]],
    alias_map: Dict[str, int],
    id_to_name: Dict[int, str],
    matcher: Any,
    prior_event_scores: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Run all 10 analysis steps on one real multi-outlet case study event."""
    articles = sorted(event_data["articles"], key=lambda a: (_parse_ts(a.get("published_at")), a["short_id"]))
    outlets_seen = Counter(normalize_outlet_identity(a["outlet"]) for a in articles)

    # Step 3: Dictionary extraction audit vs event targets (highlights OOV gaps transparently)
    dict_extracted_per_doc: List[List[str]] = []
    for a in articles:
        eids = extract_dict_entities_from_text(a["cleaned_text"], alias_map, compiled_matcher=matcher)
        dict_extracted_per_doc.append(sorted(id_to_name[eid] for eid in eids))
    dict_union = sorted({name for names in dict_extracted_per_doc for name in names})

    primary_entities = event_data["primary_entities"]
    primary_can = primary_entities[0]["canonical_name"]
    alias_lookup = {e["canonical_name"]: e["aliases"] for e in primary_entities}

    # Step 4 & 9: Classify predicted lexicon impact + extract verbatim evidence sentence per (article, entity)
    per_article_records: List[Dict[str, Any]] = []
    lex_agreement_hits = 0
    lex_total = 0

    for a in articles:
        norm_out = normalize_outlet_identity(a["outlet"])
        imp_entries: Dict[str, Dict[str, Any]] = {}
        for cname, g_info in a["annotated_reported_impacts"].items():
            aliases = alias_lookup.get(cname, [cname])
            ctx = extract_entity_context(a["cleaned_text"], aliases, mode="window", window_before=1, window_after=1)
            lex_pred = predict_lexicon_rule(
                [{"text": a["cleaned_text"], "canonical_name": cname, "aliases": aliases}],
                context_mode="window",
            )[0]
            lex_total += 1
            if lex_pred["impact_label"] == g_info["label"]:
                lex_agreement_hits += 1
            imp_entries[cname] = {
                "reported_label": g_info["label"],
                "reported_confidence": float(g_info["confidence"]),
                "lexicon_pred_label": lex_pred["impact_label"],
                "evidence_sentence": ctx.evidence_sentence,
            }
        per_article_records.append(
            {
                "short_id": a["short_id"],
                "url": a["url"],
                "outlet": norm_out,
                "published_at": a.get("published_at"),
                "language_bucket": a.get("language_bucket"),
                "cleaned_text": a["cleaned_text"],
                "impacts": imp_entries,
            }
        )

    # Step 5, 6, 8, 10: Build prefix consensus timeline over article arrival sequence (for primary & all entities)
    timeline_steps: List[Dict[str, Any]] = []
    entity_score_traj: Dict[str, List[float]] = defaultdict(list)

    # Keep temporary copy of trust_state to evaluate prefix steps without mutating outer state prematurely
    for step_idx in range(1, len(per_article_records) + 1):
        prefix = per_article_records[:step_idx]
        cur_art = prefix[-1]
        # Primary entity prefix observations
        prim_raw = [
            (r["outlet"], r["impacts"][primary_can]["reported_label"], r["impacts"][primary_can]["reported_confidence"], r["cleaned_text"])
            for r in prefix if primary_can in r["impacts"]
        ]
        if not prim_raw:
            continue

        # Unweighted baseline (raw articles without outlet collapse or trust/syndication)
        u_lbl = compute_consensus([x[1] for x in prim_raw], [x[2] for x in prim_raw])
        u_score = sum(signed_impact(x[1], x[2]) for x in prim_raw) / len(prim_raw)
        u_disagr = compute_disagreement([x[1] for x in prim_raw])

        # Sacred Consensus (outlet collapse + syndication factors + pre-event trust)
        collapsed = collapse_outlet_claims(prim_raw)
        c_outlets = [x[0] for x in collapsed]
        c_labels = [x[1] for x in collapsed]
        c_confs = [x[2] for x in collapsed]
        c_texts = [x[3] for x in collapsed]
        weights = [float(trust_state.get(o, {}).get("trust", DEFAULT_TRUST)) for o in c_outlets]
        syn_f, _ = compute_syndication_factors(c_texts) if sum(1 for t in c_texts if t) >= 2 else ([1.0] * len(collapsed), len(collapsed))
        s_lbl, s_score, s_disagr = compute_sacred_consensus(c_labels, c_confs, weights=weights, syndication_factors=syn_f)

        entity_score_traj[primary_can].append(s_score)
        drift = compute_narrative_drift(entity_score_traj[primary_can])
        neg_share = sum(1 for x in collapsed if x[1] == "negative") / len(collapsed)

        # Compute cross-entity negative spillover within prefix
        other_negs = []
        for ent in primary_entities[1:]:
            ec = ent["canonical_name"]
            e_obs = [r["impacts"][ec]["reported_label"] for r in prefix if ec in r["impacts"]]
            if e_obs:
                other_negs.append(sum(1 for l in e_obs if l == "negative") / len(e_obs))
        spill = sum(other_negs) / len(other_negs) if other_negs else neg_share
        sci_score, sci_status = compute_situation_criticality(
            neg_severity=neg_share, drift_velocity=drift, spillover_ratio=spill, disagreement=s_disagr
        )

        timeline_steps.append(
            {
                "step": step_idx,
                "timestamp": cur_art["published_at"],
                "outlet": cur_art["outlet"],
                "short_id": cur_art["short_id"],
                "unweighted_label": u_lbl,
                "unweighted_score": round(u_score, 4),
                "unweighted_disagreement": round(u_disagr, 4),
                "sacred_label": s_lbl,
                "sacred_score": round(s_score, 4),
                "sacred_disagreement": round(s_disagr, 4),
                "sci_score": round(sci_score, 4),
                "sci_status": sci_status,
            }
        )

    # Step 7 & 10: Perform full chronological event-level Sacred Consensus & trust update via production aggregate_event_consensus
    entity_claims_for_agg: Dict[int, List[Tuple[str, str, float, str]]] = defaultdict(list)
    ent_id_map = {e["canonical_name"]: idx + 1 for idx, e in enumerate(primary_entities)}
    unweighted_by_entity: Dict[str, Dict[str, Any]] = {}

    for ent in primary_entities:
        cname = ent["canonical_name"]
        kid = ent_id_map[cname]
        raw_claims = [
            (r["outlet"], r["impacts"][cname]["reported_label"], r["impacts"][cname]["reported_confidence"], r["cleaned_text"])
            for r in per_article_records if cname in r["impacts"]
        ]
        entity_claims_for_agg[kid] = raw_claims
        u_lbl = compute_consensus([x[1] for x in raw_claims], [x[2] for x in raw_claims])
        u_sig = sum(signed_impact(x[1], x[2]) for x in raw_claims) / len(raw_claims)
        unweighted_by_entity[cname] = {
            "unweighted_label": u_lbl,
            "unweighted_score": round(u_sig, 4),
            "unweighted_disagreement": round(compute_disagreement([x[1] for x in raw_claims]), 4),
            "raw_article_count": len(raw_claims),
        }

    # Snapshot trust before event for exact before/after attribution
    pre_trust = {o: round(float(trust_state.get(o, {}).get("trust", DEFAULT_TRUST)), 4) for o in outlets_seen}
    agg_results = aggregate_event_consensus(
        event_id=len(per_article_records),
        entity_claims=entity_claims_for_agg,
        trust_state=trust_state,
    )
    post_trust = {
        o: {
            "trust_score": round(float(trust_state[o]["trust"]), 4),
            "status": classify_source_status(float(trust_state[o]["trust"])),
            "claims": int(trust_state[o]["claims"]),
            "drifts": int(trust_state[o]["drifts"]),
            "delta": round(float(trust_state[o]["trust"]) - pre_trust[o], 4),
        }
        for o in sorted(outlets_seen.keys())
    }

    id_to_cname = {v: k for k, v in ent_id_map.items()}
    comparison_by_entity: Dict[str, Dict[str, Any]] = {}
    for res in agg_results:
        cname = id_to_cname[res.entity_id]
        u_info = unweighted_by_entity[cname]
        comparison_by_entity[cname] = {
            **u_info,
            "sacred_label": res.consensus_label,
            "sacred_score": round(res.sacred_score, 4),
            "sacred_disagreement": round(res.disagreement_score, 4),
            "collapsed_outlet_count": res.num_sources,
        }

    # Preserve contradictory & minority evidence explicitly
    minority_and_contradictory: List[Dict[str, Any]] = []
    for ent in primary_entities:
        cname = ent["canonical_name"]
        rows_for_ent = [r for r in per_article_records if cname in r["impacts"]]
        cnt = Counter(r["impacts"][cname]["reported_label"] for r in rows_for_ent)
        if len(cnt) >= 2:
            majority_lbl = cnt.most_common(1)[0][0]
            for r in rows_for_ent:
                lbl = r["impacts"][cname]["reported_label"]
                if lbl != majority_lbl:
                    minority_and_contradictory.append({
                        "entity": cname,
                        "outlet": r["outlet"],
                        "short_id": r["short_id"],
                        "majority_reported": majority_lbl,
                        "minority_reported": lbl,
                        "evidence_sentence": r["impacts"][cname]["evidence_sentence"],
                    })

    # Per-outlet stance distribution across all primary entities in this event
    outlet_dist: Dict[str, Dict[str, int]] = defaultdict(lambda: {"positive": 0, "negative": 0, "neutral": 0})
    for r in per_article_records:
        for imp in r["impacts"].values():
            outlet_dist[r["outlet"]][imp["reported_label"]] += 1

    return {
        "event_id": event_data["event_id_str"],
        "title": event_data["title"],
        "domain": event_data["domain"],
        "num_articles": len(articles),
        "participating_outlets": dict(sorted(outlets_seen.items())),
        "dict_extracted_entities": dict_union,
        "oov_target_entities": [e["canonical_name"] for e in primary_entities if not e["in_dict"]],
        "lexicon_vs_annotated_agreement": round(lex_agreement_hits / lex_total, 4) if lex_total else 0.0,
        "comparison_by_entity": comparison_by_entity,
        "timeline": timeline_steps,
        "final_sci": {
            "score": timeline_steps[-1]["sci_score"] if timeline_steps else 0.0,
            "status": timeline_steps[-1]["sci_status"] if timeline_steps else "STABLE",
        },
        "outlet_impact_distribution": dict(outlet_dist),
        "minority_and_contradictory_evidence": minority_and_contradictory,
        "pre_event_trust": pre_trust,
        "post_event_trust": post_trust,
        "missing_sources": list(event_data["missing_sources"]),
        "collection_limitations": event_data["collection_limitations"],
        "articles": per_article_records,
    }


def generate_case_study_plots(
    results: Mapping[str, Any],
    out_dir: Path = RESULTS_DIR,
) -> List[str]:
    """Generate all 4 core visual suites: timelines, outlet distributions, disagreement/SCI, and trust evolution."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    saved: List[str] = []
    studies = results["case_studies"]

    # 1. Event Timelines (Sacred Consensus Score vs Unweighted Mean Score)
    fig, axes = plt.subplots(1, len(studies), figsize=(14, 4.3), sharey=True)
    if len(studies) == 1:
        axes = [axes]
    for ax, st in zip(axes, studies):
        tl = st["timeline"]
        xs = [row["step"] for row in tl]
        ax.plot(xs, [row["unweighted_score"] for row in tl], marker="o", linestyle="--", label="Unweighted Mean")
        ax.plot(xs, [row["sacred_score"] for row in tl], marker="s", linewidth=2.0, label="Sacred Consensus")
        ax.axhline(0.0, color="gray", linestyle=":", alpha=0.6)
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{r['outlet'][:6]}\n({r['step']})" for r in tl], fontsize=7, rotation=20)
        ax.set_ylim(-1.05, 1.05)
        ax.set_title(st["event_id"], fontsize=10)
        ax.grid(True, linestyle="--", alpha=0.35)
    axes[0].set_ylabel("Signed Reported Impact Score")
    axes[-1].legend(fontsize=8)
    fig.suptitle("Chronological Event Timelines: Sacred Consensus vs. Unweighted Mean", y=0.99)
    p1 = out_dir / "case_study_event_timelines.png"
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(str(p1))

    # 2. Outlet-Wise Impact Distributions across all 3 Case Studies
    fig, axes = plt.subplots(1, len(studies), figsize=(14, 4.3))
    if len(studies) == 1:
        axes = [axes]
    for ax, st in zip(axes, studies):
        dist = st["outlet_impact_distribution"]
        outlets = sorted(dist.keys())
        ox = np.arange(len(outlets))
        pos = np.array([dist[o]["positive"] for o in outlets])
        neu = np.array([dist[o]["neutral"] for o in outlets])
        neg = np.array([dist[o]["negative"] for o in outlets])
        ax.bar(ox, pos, label="Positive", color="#2F9E8F")
        ax.bar(ox, neu, bottom=pos, label="Neutral", color="#8FA3B0")
        ax.bar(ox, neg, bottom=pos + neu, label="Negative", color="#E0654F")
        ax.set_xticks(ox)
        ax.set_xticklabels(outlets, rotation=22, ha="right", fontsize=8)
        ax.set_title(st["event_id"], fontsize=10)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].set_ylabel("Mention Count (Outlet-Reported)")
    axes[-1].legend(fontsize=8)
    fig.suptitle("Outlet-Wise Reported Impact Distribution (Not Factual Verification)", y=0.99)
    p2 = out_dir / "case_study_outlet_impacts.png"
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(str(p2))

    # 3. Narrative Disagreement & SCI Over Time
    fig, axes = plt.subplots(1, len(studies), figsize=(14, 4.3), sharey=True)
    if len(studies) == 1:
        axes = [axes]
    for ax, st in zip(axes, studies):
        tl = st["timeline"]
        xs = [row["step"] for row in tl]
        ax.plot(xs, [row["sacred_disagreement"] for row in tl], marker="o", label="Entropy Disagreement (D)")
        ax.plot(xs, [row["sci_score"] for row in tl], marker="^", label="Situation Criticality (SCI)")
        ax.axhline(0.65, color="#E0654F", linestyle="--", alpha=0.6, label="Contested / Escalating (0.65)")
        ax.set_xticks(xs)
        ax.set_ylim(0.0, 1.05)
        ax.set_xlabel("Chronological Article Step")
        ax.set_title(f"{st['event_id']} ({st['final_sci']['status']})", fontsize=9.5)
        ax.grid(True, linestyle="--", alpha=0.35)
    axes[0].set_ylabel("Normalized Index [0, 1]")
    axes[-1].legend(fontsize=7.5)
    fig.suptitle("Narrative Disagreement (D) & Situation Criticality Index (SCI) Over Time", y=0.99)
    p3 = out_dir / "case_study_disagreement_over_time.png"
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(str(p3))

    # 4. Source Trust Evolution Across Chronological Case Studies
    traj = results["global_trust_trajectory"]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    events_x = ["Initial (0.50)"] + [s["event_id"] for s in studies]
    xs = np.arange(len(events_x))
    for outlet, vals in sorted(traj.items()):
        ax.plot(xs, vals, marker="o", linewidth=1.8, label=outlet)
    ax.axhline(0.65, color="green", linestyle="--", alpha=0.6, label="Authenticated (0.65)")
    ax.axhline(0.40, color="red", linestyle="--", alpha=0.6, label="Blocked (0.40)")
    ax.set_xticks(xs)
    ax.set_xticklabels(events_x, fontsize=9)
    ax.set_ylim(0.25, 0.85)
    ax.set_ylabel("Source Trust Score")
    ax.set_title("Cross-Event Source Trust Evolution Across Real Hindi OSINT Case Studies")
    ax.legend(fontsize=8, ncol=3)
    ax.grid(True, linestyle="--", alpha=0.35)
    p4 = out_dir / "case_study_trust_evolution.png"
    fig.tight_layout()
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved.append(str(p4))

    return saved


def run_case_studies(
    corpus_path: str = DEFAULT_CORPUS_PATH,
    generate_visuals: bool = True,
) -> Dict[str, Any]:
    """Execute full end-to-end real-world case study evaluation across all events chronologically."""
    with open(corpus_path, "r", encoding="utf-8") as f:
        corpus = json.load(f)

    # Order events chronologically by their earliest published article
    corpus = sorted(corpus, key=lambda ev: min(_parse_ts(a.get("published_at")) for a in ev["articles"]))

    alias_map, id_to_name, _ = load_dictionary_index(DICT_FILE)
    matcher = compile_alias_matcher(alias_map)

    trust_state: Dict[str, Dict[str, Any]] = {}
    all_outlets = sorted({normalize_outlet_identity(a["outlet"]) for ev in corpus for a in ev["articles"]})
    trust_trajectories: Dict[str, List[float]] = {o: [DEFAULT_TRUST] for o in all_outlets}

    studies_out: List[Dict[str, Any]] = []
    for ev in corpus:
        res = analyze_case_study_event(ev, trust_state, alias_map, id_to_name, matcher)
        studies_out.append(res)
        for o in all_outlets:
            trust_trajectories[o].append(round(float(trust_state.get(o, {}).get("trust", DEFAULT_TRUST)), 4))

    report = {
        "epistemic_notice": (
            "Reported impacts measure outlet-level media framing rather than verified objective ground truth. "
            "High disagreement indicates legitimate multi-perspective coverage or unresolved debate, not misinformation."
        ),
        "num_case_studies": len(studies_out),
        "total_real_articles": sum(s["num_articles"] for s in studies_out),
        "case_studies": studies_out,
        "global_trust_trajectory": trust_trajectories,
    }
    report["plots"] = generate_case_study_plots(report) if generate_visuals else []
    return report


def render_markdown_report(report: Mapping[str, Any]) -> str:
    lines = [
        "# Real-World Hindi OSINT Case Study Analysis Report",
        "",
        f"> **Methodological Caution:** {report['epistemic_notice']}",
        "",
        f"- **Corpus Scope:** {report['num_case_studies']} real-world events encompassing **{report['total_real_articles']} real Hindi/code-mixed articles**.",
        "",
    ]
    for st in report["case_studies"]:
        lines.extend([
            f"## {st['title']}",
            "",
            f"- **Domain:** {st['domain']} | **Articles:** {st['num_articles']} | **Participating Outlets:** `{json.dumps(st['participating_outlets'])}`",
            f"- **Dictionary-Extracted Entities (`entity_dict.json`):** `{st['dict_extracted_entities']}` | **OOV Entities (Preserved by Case Audit):** `{st['oov_target_entities']}`",
            f"- **Lexicon Rule vs. Annotated Framing Agreement:** `{st['lexicon_vs_annotated_agreement']:.4f}`",
            f"- **Situation Criticality Index (Final):** `SCI = {st['final_sci']['score']:.4f}` (`{st['final_sci']['status']}`)",
            "",
            "### Sacred Consensus vs. Unweighted Aggregation",
            "",
            "| Target Entity | Unweighted Label (Raw Votes) | Unweighted Score | Unweighted D | Sacred Label (Outlets Collapsed) | Sacred Score | Sacred D |",
            "|---|---|---:|---:|---|---:|---:|",
        ])
        for cname, cv in st["comparison_by_entity"].items():
            lines.append(
                f"| `{cname}` | `{cv['unweighted_label']}` ({cv['raw_article_count']} arts) | {cv['unweighted_score']:+.4f} | "
                f"{cv['unweighted_disagreement']:.4f} | `{cv['sacred_label']}` ({cv['collapsed_outlet_count']} outlets) | "
                f"{cv['sacred_score']:+.4f} | {cv['sacred_disagreement']:.4f} |"
            )

        lines.extend(["", "### Preserved Minority & Contradictory Evidence", ""])
        if st["minority_and_contradictory_evidence"]:
            for ev in st["minority_and_contradictory_evidence"]:
                lines.append(
                    f"- **`{ev['entity']}` (`{ev['outlet']}` / `{ev['short_id']}`)** reported `{ev['minority_reported']}` "
                    f"(diverging from majority `{ev['majority_reported']}`): \"{ev['evidence_sentence']}\""
                )
        else:
            lines.append("- *All participating outlets aligned on reported entity direction across this event window.*")

        lines.extend(["", "### Post-Event Source Trust Evolution", ""])
        for o, pdata in st["post_event_trust"].items():
            lines.append(
                f"- `{o}`: trust `{pdata['trust_score']:.4f}` (`{pdata['status']}`, $\Delta = {pdata['delta']:+.4f}$, claims={pdata['claims']}, drifts={pdata['drifts']})"
            )

        lines.extend(["", "### Missing Sources & Collection Limitations", ""])
        for ms in st["missing_sources"]:
            lines.append(f"- Missing perspective: {ms}")
        lines.append(f"- Collection limitation: {st['collection_limitations']}")
        lines.append("")

    if report.get("plots"):
        lines.extend(["## Generated Visualizations", ""])
        for p in report["plots"]:
            lines.append(f"- `{p}`")

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run real-world Hindi OSINT case studies.")
    parser.add_argument("--input", default=DEFAULT_CORPUS_PATH)
    args = parser.parse_args()

    report = run_case_studies(corpus_path=args.input)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "case_studies_results.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    md = render_markdown_report(report)
    with open(RESULTS_DIR / "case_studies_report.md", "w", encoding="utf-8") as f:
        f.write(md)
    print(md)


if __name__ == "__main__":
    main()
