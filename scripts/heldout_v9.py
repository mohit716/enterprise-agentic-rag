"""Frozen, previously unused EAR-6 question set over the existing 212 docs.

Documents are the first eight after sorting eligible non-target documents by
SHA-256("EAR-6-heldout-v1:" + doc_id), with content length over 2200 chars.
Questions and source anchors were fixed before V9 retrieval/evaluation runs.
These labels are evaluation-only and must never enter runtime retrieval.
"""

from __future__ import annotations

from hashlib import sha256

from scripts.evaluate_chunks_v5 import EvaluationCase, TARGET_IDS


HELDOUT_CASES = (
    EvaluationCase("H1", "For Rivermark Finance's proposed Private deployment, what data residency, KMS, and audit-export conditions must be met?",
                   ("dsid_59980f36350c4c89909a1375da7a720d",),
                   ("inference stays in customer AWS VPC", "customer-managed CMKs/HSM preferred", "Splunk SIEM audit export with request correlation")),
    EvaluationCase("H2", "How does ToolCallContext keep parallel tool results in deterministic order and make retries idempotent?",
                   ("dsid_a1a2c468352246528831a2934006babd",),
                   ("stable injection indices", "idempotency tokens across retries", "request ID plus invocation ordinal by default")),
    EvaluationCase("H3", "In a Private deployment upgrade, what should an operator check when authzMapper preflight reports prefixlist-empty?",
                   ("dsid_5547a7e1a4ea4bea84a40c78749d111d",),
                   ("run installer upgrade preflight", "provide nonempty required egress CIDR prefix list", "KMS key ARN for authzMapper")),
    EvaluationCase("H4", "What hosted latency, first-token streaming, and throughput targets did VeridianHealth set for its PoC?",
                   ("dsid_6663df1540764ec6b409d936aef40c0f",),
                   ("p95 <=120ms and p99 <=350ms E2E", "first token under 100ms at up to 40 streams", "120 QPS peak and 60 sustained")),
    EvaluationCase("H5", "For BetaAnalytics' Go SDK embedding dimension_mismatch, what caused the issue and what temporary workaround was recommended?",
                   ("dsid_4c2d42d2b7364b5daff0dc978fb50f56",),
                   ("1536-dimensional precomputed vector versus 2048 model", "float32 serialization issue", "explicit JSON number arrays or recompute with current model")),
    EvaluationCase("H6", "How does the quantization_profile_ref registry protection handle negative caching, concurrent reads, and registry errors?",
                   ("dsid_f75de9d0fb7c414883cdb2cb1da29a93",),
                   ("15-second negative cache for select failures", "singleflight coalescing", "fail open to baseline on rate-limit/error")),
    EvaluationCase("H7", "Which uptime, capacity, maintenance-notice, and credit terms remain under negotiation for Larchmont Dedicated?",
                   ("dsid_aa1ad5fc8ec34acbb70f1e3a8a47c7e4",),
                   ("99.995% customer ask versus 99.95% Redwood draft", "32 pinned GPUs plus 16 burst capacity plan", "30-day customer versus 14-day standard maintenance notice", "credit cap/payout unresolved")),
    EvaluationCase("H8", "How should the quota enforcement fix classify 429 responses and choose RateLimit headers when fallback routing changes the rejecting limiter?",
                   ("dsid_d0c88fbf235240c7b267af2935f97c49",),
                   ("distinguish quota_exceeded from per-route and concurrency limits", "headers from actual rejecting policy bucket", "single decision object through response composition")),
)


HELDOUT_ANCHORS = {
    "H1": ("All inference data", "KMS integration mandatory", "Audit log export to their SIEM"),
    "H2": ("injection_index", "idempotency_token", "request id + invocation ordinal"),
    "H3": ("prefixlist-empty", "KMS key ARN", "egress CIDR set"),
    "H4": ("p95 <= 120ms", "p99 <= 350ms", "sub-100ms first-token", "120 qps peak"),
    "H5": ("dimension_mismatch", "expected 2048", "explicit JSON arrays of numbers", "[]float32"),
    "H6": ("negative TTL to 15s", "Fail-open to baseline", "singleflight", "min=1 rps"),
    "H7": ("99.995%", "99.95%", "32 GPU pinned layout + 16 GPU burst", "30 days"),
    "H8": ("quota_exceeded", "per-route rate limit", "RateLimit-*", "decision object"),
}


def verify_heldout(documents):
    eligible = [doc for doc in documents if doc.doc_id not in TARGET_IDS and len(doc.content) > 2200]
    ordered = sorted(eligible, key=lambda doc: sha256(
        ("EAR-6-heldout-v1:" + doc.doc_id).encode()).hexdigest())
    chosen = [case.expected_doc_ids[0] for case in HELDOUT_CASES]
    if chosen != [doc.doc_id for doc in ordered[:8]]:
        raise ValueError("Held-out document selection differs from the frozen rule")
    by_id = {doc.doc_id: doc for doc in documents}
    result = {}
    for case in HELDOUT_CASES:
        doc = by_id[case.expected_doc_ids[0]]
        anchors = []
        for label in HELDOUT_ANCHORS[case.label]:
            start = doc.content.find(label)
            if start < 0:
                raise ValueError(f"Missing frozen held-out anchor for {case.label}: {label}")
            anchors.append({"doc_id": doc.doc_id, "label": label,
                            "start": start, "end": start + len(label)})
        result[case.label] = anchors
    return result
