"""CRAG relevance grader, entity coverage verification, and calibrated abstention rules."""

from __future__ import annotations

import re
from typing import List, Set

from rag.models import GradeLabel, GradeResult, RetrievedChunk
from rag.store import BM25Index, code_aware_tokenize

# Exact identifiers like error codes (HL-9999) or SKUs (HL-TIER-ENT) that MUST exist if queried.
STRICT_ID_RE = re.compile(r"\b(?:HL-\d{4}|HL-TIER-[A-Z]+|HELIOS_[A-Z0-9_]+|HLW\d)\b")

# Capitalized technical nouns / product names (excluding common English sentence starters).
TECH_ENTITY_RE = re.compile(r"\b[A-Z][A-Za-z0-9]*(?:\.[0-9]+)?\b")
IGNORED_CAPS = frozenset(
    {
        "What", "Which", "Where", "When", "How", "Why", "Who", "Does", "Did", "Can",
        "Could", "Should", "Would", "Is", "Are", "Was", "Were", "Compare", "Connect",
        "Explain", "Trace", "List", "Show", "Give", "Helios", "The", "This", "That",
        "These", "Those", "Enterprise", "Pro", "Free", "Developer", "Kubernetes",
        "API", "REST", "HTTP", "HTTPS", "TLS", "WAL", "CRC", "CRC32C", "LRU", "LSM",
        "HMAC", "SHA256", "BLAKE2b", "JSONL", "UUID", "SKU", "SKUs", "TTL", "RPS",
        "ADR", "DLQ", "GC", "IOPS", "NVMe", "SSD", "CPU", "OOM", "TSDB", "P50", "P99",
        "SIGTERM", "SIGKILL", "USD", "MS", "ID", "CLI", "SDK", "SDKs", "UTC",
        "CardinalityGuard", "TailSampler", "LeaseScheduler", "TokenService",
        "SlidingWindowCircuitBreaker", "TieredWalManager", "OpenTelemetry", "RocksDB",
        "Python", "Markdown",
    }
)


def extract_strict_ids(query: str) -> List[str]:
    """Return explicit Helios codes/SKUs/env-vars referenced in the query."""
    return list(dict.fromkeys(STRICT_ID_RE.findall(query)))


def extract_unseen_entities(query: str, corpus_vocab: Set[str]) -> List[str]:
    """Identify external product/protocol terms completely absent from the corpus."""
    missing: List[str] = []
    # 1. Strict Helios IDs: if someone asks for HL-9999 and it isn't in corpus, guaranteed unanswerable.
    for code in extract_strict_ids(query):
        if code.lower() not in corpus_vocab:
            missing.append(code)

    # 2. Proper nouns / acronyms that look like specific external tech (e.g. Stripe, GraphQL, Okta, CUDA, SAML).
    for token in TECH_ENTITY_RE.findall(query):
        if token in IGNORED_CAPS or len(token) < 3:
            continue
        low = token.lower()
        if low in corpus_vocab:
            continue
        # Only treat as a strong external entity signal if non-trivial and capitalized (product/protocol).
        if token[0].isupper() and (
            any(c.isupper() for c in token[1:]) or token.isalpha()
        ):
            # Ignore plain sentence-initial verbs/adjectives
            if low in {"after", "before", "under", "during", "between", "across", "within", "monthly"}:
                continue
            missing.append(token)
    return list(dict.fromkeys(missing))


def _query_content_terms(query: str) -> Set[str]:
    return {t for t in code_aware_tokenize(query, drop_stopwords=True) if len(t) >= 3}


def grade_retrieval(
    query: str,
    candidates: List[RetrievedChunk],
    bm25_index: BM25Index,
    corpus_vocab: Set[str],
    relevant_threshold: float = 0.0,
    ambiguous_threshold: float = -3.2,
    use_rerank_scores: bool = True,
) -> GradeResult:
    """Grade each retrieved chunk (Relevant / Ambiguous / Irrelevant) and decide abstention.

    Combines:
    1. Strict ID check (e.g. HL-9999 absent from corpus -> instant abstention).
    2. Cross-Encoder logit thresholds (when available).
    3. Lexical / conceptual term coverage & missing external-entity penalty.
    4. Special attribute check (e.g. asking for pricing in USD when corpus has no pricing).
    """
    if not candidates:
        return GradeResult(
            abstain=True,
            reason="No candidate chunks retrieved from corpus.",
            top_label=GradeLabel.IRRELEVANT,
            confidence=1.0,
        )

    strict_missing = [c for c in extract_strict_ids(query) if c.lower() not in corpus_vocab]
    if strict_missing:
        for rc in candidates:
            rc.grade = GradeLabel.IRRELEVANT
            rc.grade_confidence = 0.98
            rc.grade_reason = f"Referenced identifier not in corpus: {', '.join(strict_missing)}"
        return GradeResult(
            abstain=True,
            reason=f"Strict entity mismatch: {', '.join(strict_missing)} does not exist in the Helios corpus.",
            top_label=GradeLabel.IRRELEVANT,
            confidence=0.98,
            missing_entities=strict_missing,
            irrelevant_count=len(candidates),
        )

    # Check domain-specific out-of-scope keywords (pricing, billing, external integrations, unsupported OS)
    q_low = query.lower()
    missing_terms = extract_unseen_entities(query, corpus_vocab)
    # Remove known false-positive capitalized words already present in sub-tokens
    missing_terms = [m for m in missing_terms if m.lower() not in corpus_vocab]

    q_terms = _query_content_terms(query)
    # Attribute terms that frequently appear in unanswerable questions about real SKUs (e.g. price of HL-TIER-ENT)
    unsupported_attrs = [
        attr for attr in ("price", "pricing", "usd", "cost per month", "monthly price", "dollar", "billing", "invoice")
        if attr in q_low and all(attr not in corpus_vocab for attr in attr.split())
    ]

    rel_count = 0
    amb_count = 0
    irr_count = 0
    top_conf = 0.0
    best_label = GradeLabel.IRRELEVANT

    for rc in candidates:
        chunk_text_low = (rc.chunk.context_prefix + " " + rc.chunk.text).lower()
        chunk_toks = set(code_aware_tokenize(chunk_text_low, drop_stopwords=True))
        coverage = len(q_terms & chunk_toks) / max(1, len(q_terms))
        logit = rc.rerank_score if (use_rerank_scores and rc.rerank_score is not None) else None

        if logit is not None:
            dense = rc.dense_score if rc.dense_score is not None else 0.0
            # Strong BGE dense cosine (>= 0.60) rescues legitimate paraphrased queries where
            # lexical MS-MARCO MiniLM cross-encoders output negative logits (e.g. code/concept paraphrases).
            strong_dense_rescue = dense >= 0.60 and not missing_terms and not unsupported_attrs
            if (logit >= relevant_threshold or strong_dense_rescue) and not missing_terms and not unsupported_attrs:
                label = GradeLabel.RELEVANT
                conf = min(0.99, max(dense, 0.55 + (logit + 1.0) * 0.06))
                reason = (
                    f"Strong dense match ({dense:.2f}) confirms relevance (logit {logit:.2f})."
                    if logit < relevant_threshold
                    else f"Cross-encoder logit {logit:.2f} >= {relevant_threshold:.1f} with {coverage:.0%} term overlap."
                )
            elif (logit >= ambiguous_threshold or dense >= 0.53) and not unsupported_attrs and len(missing_terms) == 0:
                label = GradeLabel.AMBIGUOUS
                conf = max(0.40, min(0.75, 0.50 + max(0.0, dense - 0.50) * 1.2))
                reason = f"Moderate match (dense={dense:.2f}, logit={logit:.2f}, overlap={coverage:.0%})."
            elif logit >= (relevant_threshold + 2.5) and not unsupported_attrs and coverage >= 0.45:
                # Very strong match even if query capitalized an uncommon word.
                label = GradeLabel.RELEVANT
                conf = 0.72
                reason = f"Strong logit {logit:.2f} overrides unseen token {missing_terms}."
            else:
                label = GradeLabel.IRRELEVANT
                if unsupported_attrs:
                    reason = f"Requested attribute ({', '.join(unsupported_attrs)}) is absent from corpus."
                    conf = 0.92
                elif missing_terms:
                    reason = f"Unseen entities ({', '.join(missing_terms[:3])}) with logit {logit:.2f}."
                    conf = 0.90
                else:
                    reason = f"Low cross-encoder logit {logit:.2f} and weak dense match ({dense:.2f})."
                    conf = min(0.95, 0.55 + abs(logit - ambiguous_threshold) * 0.08)
        else:
            dense = rc.dense_score if rc.dense_score is not None else 0.0
            if not unsupported_attrs and not missing_terms and (dense >= 0.52 or coverage >= 0.35):
                label = GradeLabel.RELEVANT
                conf = min(0.9, max(dense, coverage))
                reason = f"Dense={dense:.2f}, overlap={coverage:.0%}."
            elif not unsupported_attrs and not missing_terms and dense >= 0.40:
                label = GradeLabel.AMBIGUOUS
                conf = 0.5
                reason = f"Moderate dense similarity ({dense:.2f})."
            else:
                label = GradeLabel.IRRELEVANT
                conf = 0.85
                reason = f"Insufficient relevance (dense={dense:.2f}, missing={missing_terms})."

        rc.grade = label
        rc.grade_confidence = round(float(conf), 3)
        rc.grade_reason = reason

        if label == GradeLabel.RELEVANT:
            rel_count += 1
        elif label == GradeLabel.AMBIGUOUS:
            amb_count += 1
        else:
            irr_count += 1

        if rc.rank == 1:
            best_label = label
            top_conf = conf

    # Decide abstention: require at least one RELEVANT chunk or strong AMBIGUOUS without missing entities.
    # Notice: check if any unseen technical entity is completely absent from BM25 vocab.
    truly_missing = [e for e in missing_terms if not bm25_index.has_term(e)]
    abstain = False
    reason = ""

    if unsupported_attrs:
        abstain = True
        reason = f"The corpus does not contain information about {', '.join(unsupported_attrs)}."
    elif truly_missing and rel_count == 0:
        abstain = True
        reason = f"Query references concepts not documented in Helios corpus: {', '.join(truly_missing[:3])}."
    elif rel_count == 0 and amb_count == 0:
        abstain = True
        reason = "All retrieved chunks graded irrelevant under CRAG thresholds."
    elif rel_count == 0 and amb_count > 0:
        # Only keep ambiguous results if the query has real corpus IDF signal (no missing entities)
        if truly_missing:
            abstain = True
            reason = f"Only ambiguous matches found and query mentions unseen terms: {', '.join(truly_missing[:3])}."
        else:
            # Check max logit among candidates to avoid answering total gibberish
            max_logit = max((c.rerank_score for c in candidates if c.rerank_score is not None), default=0.0)
            max_dense = max((c.dense_score for c in candidates if c.dense_score is not None), default=0.0)
            if use_rerank_scores and max_logit < ambiguous_threshold and max_dense < 0.53:
                abstain = True
                reason = f"Best candidate logit ({max_logit:.2f}) and dense score ({max_dense:.2f}) fell below floor."
            else:
                reason = f"Proceeding cautiously with {amb_count} ambiguous chunk(s)."
    else:
        reason = f"Grounded by {rel_count} relevant and {amb_count} ambiguous chunk(s)."

    if rel_count > 0:
        best_label = GradeLabel.RELEVANT
    elif amb_count > 0 and not abstain:
        best_label = GradeLabel.AMBIGUOUS
    else:
        best_label = GradeLabel.IRRELEVANT

    return GradeResult(
        abstain=abstain,
        reason=reason,
        top_label=best_label,
        confidence=round(float(top_conf), 3),
        missing_entities=truly_missing,
        relevant_count=rel_count,
        ambiguous_count=amb_count,
        irrelevant_count=irr_count,
    )
