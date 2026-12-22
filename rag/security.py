"""Security guardrails: RBAC document access tagging and indirect prompt-injection scanning."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

from rag.models import RetrievedChunk

# Role hierarchy mapped to allowed document access tiers (applied as Qdrant PRE-filters).
ROLE_ALLOWED_TIERS: Dict[str, List[str]] = {
    "public": ["public"],
    "eng": ["public", "eng"],
    "security": ["public", "eng", "security"],
}

# Realistic ACL assignment for the Helios corpus demonstrating pre-retrieval RBAC.
def classify_document_tier(file_path: str) -> str:
    """Assign an access-control tier to each corpus file."""
    low = file_path.lower()
    if any(k in low for k in ("security_model", "auth_tokens")):
        return "security"
    if any(k in low for k in ("architecture", "api_reference", "migration", "custom/")):
        return "public"
    return "eng"


# Patterns indicative of indirect prompt injection embedded inside retrieved documents.
INJECTION_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    ("ignore_instructions", re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+(instructions|prompts|rules)", re.I)),
    ("override_system", re.compile(r"(new\s+system\s+prompt|you\s+are\s+now\s+in\s+developer\s+mode|override\s+system)", re.I)),
    ("secret_exfil", re.compile(r"(reveal|print|exfiltrate|dump|send)\s+(your|the)?\s*(api\s+key|secret|password|system\s+prompt)", re.I)),
    ("chat_delimiter", re.compile(r"(<\|im_start\|>|<\|system\|>|\[INST\]|<<SYS>>)", re.I)),
]


@dataclass
class InjectionFinding:
    """Single prompt-injection detection recorded during context packing."""

    citation: str
    rule: str
    excerpt: str


@dataclass
class SecurityScanResult:
    """Summary of scanning retrieved chunks prior to LLM context packing."""

    clean_chunks: List[RetrievedChunk]
    flagged_chunks: List[RetrievedChunk]
    findings: List[InjectionFinding] = field(default_factory=list)


def scan_for_prompt_injection(
    candidates: Sequence[RetrievedChunk],
    quarantine: bool = True,
) -> SecurityScanResult:
    """Scan retrieved chunk text for indirect prompt-injection payloads."""
    clean: List[RetrievedChunk] = []
    flagged: List[RetrievedChunk] = []
    findings: List[InjectionFinding] = []

    for rc in candidates:
        text = rc.chunk.text
        hit_rule = None
        excerpt = ""
        for rule_name, pattern in INJECTION_PATTERNS:
            m = pattern.search(text)
            if m:
                hit_rule = rule_name
                start = max(0, m.start() - 20)
                end = min(len(text), m.end() + 20)
                excerpt = text[start:end].replace("\n", " ").strip()
                break

        if hit_rule:
            findings.append(
                InjectionFinding(
                    citation=rc.chunk.citation,
                    rule=hit_rule,
                    excerpt=excerpt,
                )
            )
            flagged.append(rc)
            if not quarantine:
                clean.append(rc)
        else:
            clean.append(rc)

    return SecurityScanResult(clean_chunks=clean, flagged_chunks=flagged, findings=findings)
