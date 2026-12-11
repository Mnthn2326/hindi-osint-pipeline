# Human Annotation Guidelines: Hindi OSINT Event & Entity Impact

## 1. Scope & Granularity
Annotators label records drawn from `research_dataset/processed/processed_articles.jsonl` grouped by `candidate_event_id`.

## 2. Task A — Event Cluster Verification
For each `candidate_event_id`, verify whether all grouped articles refer to the **same real-world event occurrence** within its temporal window:
- `SAME_EVENT`: Same real-world occurrence (even if framed from different angles).
- `SPLIT_NEEDED`: Merged distinct occurrences (e.g., two separate market sessions or unrelated stories).
- `SYNDICATED_COPY`: Near-identical agency wire text republished across outlets (`PTI/भाषा`, `ANI`, `IANS`).

## 3. Task B — Entity-Level Impact Annotation (Per Article × Entity)
For each target entity in an article, assign:
- **`positive`**: Event is reported/framed as beneficial, strengthening, approving, or stabilizing for the entity.
- **`negative`**: Event is reported/framed as harmful, weakening, criticizing, penalizing, or destabilizing for the entity.
- **`neutral`**: Factual/procedural mention without directional effect, or explicit statement of no impact.
- **`mixed`**: Same single article explicitly reports both positive and negative effects on the same entity.

Also record:
- `intensity` in `[-1.0, +1.0]` (strength of reported impact).
- `evidence_sentence`: Exact sentence(s) supporting the judgment (preserving negation/attribution).

## 4. Task C — Event-Level Ground-Truth Consensus
Across all independent reports in the verified event for an entity:
- Assign `positive`, `negative`, or `neutral` if credible independent reporting converges.
- Assign **`mixed`** when genuinely conflicting/contested credible reporting exists (do not force a majority label on genuinely contested narratives).

## 5. Quality & Agreement Requirements
- Dual annotation on at least 20% overlap (minimum 50 events / 200 article-entity pairs).
- Report Cohen's $\kappa$ / Krippendorff's $\alpha$ before freezing `research_dataset/splits/test.jsonl`.
