"""Near-duplicate and syndicated Hindi news detection.

Provides deterministic text normalization, shingling, MinHash, SimHash,
TF-IDF cosine similarity, optional dense embedding cosine similarity, and
body-gated clustering for syndicated/paraphrased news detection.

Note: Similarity thresholds are experimental hyperparameters calibrated on
controlled Hindi news benchmarks (see `research/experiments/evaluate_dedup.py`),
not universal constants.
"""

import hashlib
import html
import re
import unicodedata
from collections import Counter
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Wire agency markers & outlet boilerplate commonly injected into syndicated Hindi news
_WIRE_TAG_RE = re.compile(
    r"\((?:भाषा|पीटीआई(?:-भाषा)?|एएनआई|वार्ता|यूएनआई|आईएएनएस|PTI|ANI|IANS|UNI)\)",
    re.IGNORECASE,
)
_DATELINE_PREFIX_RE = re.compile(
    r"^(?:[\u0900-\u097Fa-zA-Z\s]{2,25}(?:,\s*\d{1,2}\s*[\u0900-\u097Fa-zA-Z]+)?\s*(?:\([^)]{1,20}\))?\s*[:\-–—]\s*)"
)
_TRAILING_BOILERPLATE_RE = re.compile(
    r"(?:यह भी पढ़ें|और पढ़ें|डिस्क्लेमर|Read more|Also read|Disclaimer)\s*[:\-–—].*$",
    re.IGNORECASE | re.DOTALL,
)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_PUNCT_RE = re.compile(r"[।॥\|,\.;:!?()\[\]{}\"'‘’“”\-–—_/\\]+")
_WHITESPACE_RE = re.compile(r"\s+")

# Pre-seeded 64-bit mixing constants for deterministic MinHash (no external deps)
_MASK64 = (1 << 64) - 1
_PRIME64 = 0x9E3779B97F4A7C15

# Default experimental hyperparameters (calibrated via research/experiments/evaluate_dedup.py)
DEFAULT_MINHASH_THRESHOLD = 0.25
DEFAULT_SIMHASH_THRESHOLD = 0.65
DEFAULT_TFIDF_THRESHOLD = 0.35
DEFAULT_HYBRID_THRESHOLD = 0.30
DEFAULT_BODY_MIN_CHARS = 50


def _generate_minhash_seeds(num_perm: int) -> Tuple[Tuple[int, int], ...]:
    """Generate deterministic odd multiplier + additive pairs for 64-bit MinHash."""
    seeds = []
    for i in range(num_perm):
        digest = hashlib.blake2b(f"minhash-perm-{i}".encode("utf-8"), digest_size=16).digest()
        a = int.from_bytes(digest[:8], "little") | 1
        b = int.from_bytes(digest[8:], "little")
        seeds.append((a, b))
    return tuple(seeds)


_MINHASH_SEEDS_128 = _generate_minhash_seeds(128)
_MINHASH_A_128 = np.array([a for a, _ in _MINHASH_SEEDS_128], dtype=np.uint64)[:, None]
_MINHASH_B_128 = np.array([b for _, b in _MINHASH_SEEDS_128], dtype=np.uint64)[:, None]
_PRIME64_NP = np.uint64(_PRIME64)


def _hash64(token: str) -> int:
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little")


def normalize_for_dedup(text: str, strip_wire_tags: bool = True) -> str:
    """Normalize Hindi/English news text for fingerprinting and similarity scoring."""
    if not text:
        return ""
    cleaned = unicodedata.normalize("NFC", html.unescape(text))
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    if strip_wire_tags:
        cleaned = _TRAILING_BOILERPLATE_RE.sub(" ", cleaned)
        cleaned = _WIRE_TAG_RE.sub(" ", cleaned)
        cleaned = _DATELINE_PREFIX_RE.sub("", cleaned.strip())
    # Normalize Devanagari nukta variants commonly swapped across outlets
    cleaned = (
        cleaned.replace("\u0958", "\u0915")  # क़ -> क
        .replace("\u0959", "\u0916")       # ख़ -> ख
        .replace("\u095a", "\u0917")       # ग़ -> ग
        .replace("\u095b", "\u091c")       # ज़ -> ज
        .replace("\u095e", "\u092b")       # फ़ -> फ
    )
    cleaned = _PUNCT_RE.sub(" ", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip().lower()
    return cleaned


def split_headline_and_body(raw_text: str) -> Tuple[str, str]:
    """Split an article into (headline, body) if multi-part structure is present."""
    if not raw_text:
        return "", ""
    text = unicodedata.normalize("NFC", html.unescape(raw_text)).strip()
    if "\n\n" in text:
        head, body = text.split("\n\n", 1)
        return head.strip(), body.strip()
    if "\n" in text:
        head, body = text.split("\n", 1)
        return head.strip(), body.strip()

    sentences = [s.strip() for s in re.split(r"(?<=[।.?!])\s+", text) if s.strip()]
    if len(sentences) >= 2:
        return sentences[0], " ".join(sentences[1:])
    return text, ""


def extract_shingles(text: str, mode: str = "word3_char5") -> Set[str]:
    """Build lexical shingle set from normalized text."""
    norm = normalize_for_dedup(text)
    if not norm:
        return set()

    tokens = norm.split()
    shingles: Set[str] = set()

    if mode in ("word3", "word3_char5"):
        k = min(3, len(tokens))
        if k > 0:
            for i in range(len(tokens) - k + 1):
                shingles.add("w:" + " ".join(tokens[i : i + k]))

    if mode in ("char5", "word3_char5"):
        compact = norm.replace(" ", "_")
        ck = min(5, len(compact))
        if ck > 0:
            for i in range(len(compact) - ck + 1):
                shingles.add("c:" + compact[i : i + ck])

    if not shingles and tokens:
        shingles.update("w:" + tok for tok in tokens)
    return shingles


def exact_jaccard_similarity(text_a: str, text_b: str, mode: str = "word3_char5") -> float:
    """Compute exact Jaccard similarity over shingle sets."""
    s_a = extract_shingles(text_a, mode=mode)
    s_b = extract_shingles(text_b, mode=mode)
    if not s_a or not s_b:
        return 0.0
    union = len(s_a | s_b)
    return len(s_a & s_b) / union if union else 0.0


def compute_minhash(
    text: str,
    num_perm: int = 128,
    mode: str = "word3_char5",
) -> Tuple[int, ...]:
    """Compute a deterministic MinHash signature of length `num_perm`."""
    shingles = extract_shingles(text, mode=mode)
    if not shingles:
        return tuple(_MASK64 for _ in range(num_perm))

    base_hashes = np.fromiter((_hash64(sh) for sh in shingles), dtype=np.uint64, count=len(shingles))[None, :]
    if num_perm == 128:
        a_arr, b_arr = _MINHASH_A_128, _MINHASH_B_128
    else:
        seeds = _generate_minhash_seeds(num_perm)
        a_arr = np.array([a for a, _ in seeds], dtype=np.uint64)[:, None]
        b_arr = np.array([b for _, b in seeds], dtype=np.uint64)[:, None]

    with np.errstate(over="ignore"):
        perm_vals = (a_arr * base_hashes + b_arr) * _PRIME64_NP
    return tuple(int(x) for x in perm_vals.min(axis=1))


def minhash_similarity(sig_a: Sequence[int], sig_b: Sequence[int]) -> float:
    """Estimate Jaccard similarity from two equal-length MinHash signatures."""
    if not sig_a or len(sig_a) != len(sig_b):
        return 0.0
    if all(v == _MASK64 for v in sig_a) or all(v == _MASK64 for v in sig_b):
        return 0.0
    matches = sum(1 for a, b in zip(sig_a, sig_b) if a == b)
    return matches / len(sig_a)


def compute_simhash(text: str, mode: str = "word3_char5") -> int:
    """Compute a 64-bit TF-weighted Charikar SimHash fingerprint."""
    norm = normalize_for_dedup(text)
    if not norm:
        return 0

    tokens = norm.split()
    weights: Counter[str] = Counter()
    if mode in ("word3", "word3_char5") and tokens:
        k = min(3, len(tokens))
        for i in range(len(tokens) - k + 1):
            weights["w:" + " ".join(tokens[i : i + k])] += 1
    if mode in ("char5", "word3_char5"):
        compact = norm.replace(" ", "_")
        ck = min(5, len(compact))
        for i in range(len(compact) - ck + 1):
            weights["c:" + compact[i : i + ck]] += 1

    if not weights:
        return 0

    accum = [0.0] * 64
    for feature, w in weights.items():
        h = _hash64(feature)
        for bit in range(64):
            if (h >> bit) & 1:
                accum[bit] += w
            else:
                accum[bit] -= w

    fingerprint = 0
    for bit in range(64):
        if accum[bit] > 0:
            fingerprint |= 1 << bit
    return fingerprint


def simhash_similarity(hash_a: int, hash_b: int) -> float:
    """Normalized Hamming similarity in [0.0, 1.0] between two 64-bit SimHashes."""
    if hash_a == 0 and hash_b == 0:
        return 0.0
    xor_val = int(hash_a) ^ int(hash_b)
    hamming = xor_val.bit_count()
    return 1.0 - (hamming / 64.0)


def tfidf_cosine_similarity(
    text_a: str,
    text_b: str,
    ngram_range: Tuple[int, int] = (3, 5),
) -> float:
    """Compute character n-gram TF-IDF cosine similarity between two texts."""
    na = normalize_for_dedup(text_a)
    nb = normalize_for_dedup(text_b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=ngram_range, sublinear_tf=True)
    mat = vec.fit_transform([na, nb])
    return float(cosine_similarity(mat[0:1], mat[1:2])[0, 0])


def tfidf_cosine_matrix(
    texts: Sequence[str],
    ngram_range: Tuple[int, int] = (3, 5),
) -> np.ndarray:
    """Compute pairwise character n-gram TF-IDF cosine similarity matrix."""
    n = len(texts)
    if n == 0:
        return np.empty((0, 0), dtype=float)
    normed = [normalize_for_dedup(t) for t in texts]
    if all(not t for t in normed):
        return np.zeros((n, n), dtype=float)
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=ngram_range, sublinear_tf=True)
    mat = vec.fit_transform(normed)
    return cosine_similarity(mat)


def embedding_cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute cosine similarity between two dense embedding vectors."""
    a = np.asarray(vec_a, dtype=float)
    b = np.asarray(vec_b, dtype=float)
    if a.size == 0 or b.size == 0 or a.shape != b.shape:
        return 0.0
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))


def _raw_pair_score(
    text_a: str,
    text_b: str,
    method: str,
    embed_a: Optional[Sequence[float]] = None,
    embed_b: Optional[Sequence[float]] = None,
) -> float:
    if method == "minhash":
        return minhash_similarity(compute_minhash(text_a), compute_minhash(text_b))
    if method == "jaccard":
        return exact_jaccard_similarity(text_a, text_b)
    if method == "simhash":
        return simhash_similarity(compute_simhash(text_a), compute_simhash(text_b))
    if method == "tfidf_cosine":
        return tfidf_cosine_similarity(text_a, text_b)
    if method == "embedding_cosine":
        if embed_a is None or embed_b is None:
            raise ValueError("embedding_cosine requires embed_a and embed_b vectors")
        return embedding_cosine_similarity(embed_a, embed_b)
    if method == "hybrid":
        mh = minhash_similarity(compute_minhash(text_a), compute_minhash(text_b))
        tf = tfidf_cosine_similarity(text_a, text_b)
        return 0.5 * mh + 0.5 * tf
    raise ValueError(f"Unsupported dedup method: {method}")


def compute_pair_similarity(
    text_a: str,
    text_b: str,
    method: str = "hybrid",
    body_guard: bool = True,
    embed_a: Optional[Sequence[float]] = None,
    embed_b: Optional[Sequence[float]] = None,
) -> float:
    """Compute pairwise near-duplicate similarity score in [0.0, 1.0].

    When `body_guard=True` and both articles contain substantial bodies
    (>= `DEFAULT_BODY_MIN_CHARS` after normalization), body similarity takes
    precedence over headline overlap so articles sharing a generic/templated
    headline with divergent content are not falsely merged, while syndicated
    bodies with tweaked headlines are still caught.
    """
    full_score = _raw_pair_score(text_a, text_b, method=method, embed_a=embed_a, embed_b=embed_b)
    if not body_guard or method == "embedding_cosine":
        return full_score

    _, body_a = split_headline_and_body(text_a)
    _, body_b = split_headline_and_body(text_b)
    norm_body_a = normalize_for_dedup(body_a)
    norm_body_b = normalize_for_dedup(body_b)

    if len(norm_body_a) >= DEFAULT_BODY_MIN_CHARS and len(norm_body_b) >= DEFAULT_BODY_MIN_CHARS:
        body_score = _raw_pair_score(body_a, body_b, method=method)
        # If full text looked high only because of headline overlap, clamp by body agreement;
        # if body itself is strongly syndicated despite headline rewrite, honor body score.
        if body_score < full_score:
            return 0.25 * full_score + 0.75 * body_score
        return max(full_score, body_score)

    return full_score


def is_near_duplicate(
    text_a: str,
    text_b: str,
    method: str = "hybrid",
    threshold: Optional[float] = None,
    body_guard: bool = True,
    embed_a: Optional[Sequence[float]] = None,
    embed_b: Optional[Sequence[float]] = None,
) -> bool:
    """Return True if two articles are near-duplicates/syndicated under `method` and `threshold`."""
    default_map = {
        "minhash": DEFAULT_MINHASH_THRESHOLD,
        "jaccard": DEFAULT_MINHASH_THRESHOLD,
        "simhash": DEFAULT_SIMHASH_THRESHOLD,
        "tfidf_cosine": DEFAULT_TFIDF_THRESHOLD,
        "hybrid": DEFAULT_HYBRID_THRESHOLD,
        "embedding_cosine": 0.92,
    }
    cutoff = default_map.get(method, DEFAULT_HYBRID_THRESHOLD) if threshold is None else float(threshold)
    score = compute_pair_similarity(
        text_a,
        text_b,
        method=method,
        body_guard=body_guard,
        embed_a=embed_a,
        embed_b=embed_b,
    )
    return score >= cutoff


def cluster_syndicated_articles(
    texts: Sequence[str],
    method: str = "hybrid",
    threshold: Optional[float] = None,
    body_guard: bool = True,
) -> List[List[int]]:
    """Group article indices into syndication clusters via complete-linkage verification.

    Uses vectorized MinHash/TF-IDF pre-filtering when `n > 15` so large batches
    avoid redundant O(N^2) TF-IDF vectorizer fits while preserving exact
    complete-linkage pair verification via `is_near_duplicate`.
    """
    n = len(texts)
    if n == 0:
        return []
    if n == 1:
        return [[0]]

    # Precompute fast candidate mask for larger batches
    candidate_matrix: Optional[np.ndarray] = None
    if n > 15 and method in ("hybrid", "minhash", "tfidf_cosine", "jaccard"):
        sigs = np.array([compute_minhash(t) for t in texts], dtype=np.uint64)
        body_texts = [split_headline_and_body(t)[1] or t for t in texts]
        body_sigs = np.array([compute_minhash(b) for b in body_texts], dtype=np.uint64)
        full_tfidf = tfidf_cosine_matrix(texts)
        body_tfidf = tfidf_cosine_matrix(body_texts)
        max_tfidf = np.maximum(full_tfidf, body_tfidf)
        candidate_matrix = max_tfidf >= 0.25
        for i in range(n):
            mh_full = (sigs[i:i + 1] == sigs).mean(axis=1)
            mh_body = (body_sigs[i:i + 1] == body_sigs).mean(axis=1)
            candidate_matrix[i] |= (np.maximum(mh_full, mh_body) >= 0.10)

    clusters: List[List[int]] = []
    for i in range(n):
        placed = False
        for cluster in clusters:
            if candidate_matrix is not None and not all(candidate_matrix[i, j] for j in cluster):
                continue
            if all(
                is_near_duplicate(
                    texts[i],
                    texts[j],
                    method=method,
                    threshold=threshold,
                    body_guard=body_guard,
                )
                for j in cluster
            ):
                cluster.append(i)
                placed = True
                break
        if not placed:
            clusters.append([i])
    return clusters
