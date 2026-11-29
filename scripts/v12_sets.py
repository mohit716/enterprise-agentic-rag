"""Frozen EAR-7 V12 development and untouched evaluation questions.

The split is SHA-256('EAR-7-v12-split-v1:' + doc_id) over eligible documents,
excluding every V4/V9/V11 question's source document. Positions 0..7 are
development; 8..15 are evaluation. IDs and anchors are scoring-only and must
never be passed to routing, retrieval, or answer generation.
"""

from __future__ import annotations

from hashlib import sha256

from scripts.evaluate_chunks_v5 import EvaluationCase, TARGET_IDS
from scripts.heldout_v9 import HELDOUT_CASES
from scripts.heldout_v11 import HELDOUT_CASES_V11


DEVELOPMENT = (
    EvaluationCase("T1", "What does a resume_token allow after a streamed function invocation disconnect?",
                   ("dsid_636a160035574dc9a5b18bd077abd515",),
                   ("resume from last successful sequence", "deterministic delta")),
    EvaluationCase("T2", "For the Crucible Health incident, what symptoms did the customer report and what root cause and mitigations did on-call confirm?",
                   ("dsid_5611f05242ae4e6b9ae68d3c3e91bd54", "dsid_0c1f1c83e8d44d2fa3a9f6c7b2d7b9f1"),
                   ("latency and 5xx spike", "throughput loss", "autoscaler oscillation and degraded GPU", "scale and drain mitigations")),
    EvaluationCase("T3", "What minimum information must Support request for SDK retry and timeout troubleshooting?",
                   ("dsid_0a7fb946ea634e1583cc85aac15a5016",),
                   ("SDK version", "request ID", "timeouts and retries", "streaming mode", "redaction")),
    EvaluationCase("T4", "What triggered the Crucible Health latency incident?",
                   ("dsid_0c1f1c83e8d44d2fa3a9f6c7b2d7b9f1",),
                   ("autoscaler cooldown policy", "degraded GPU driver")),
    EvaluationCase("T5", "What caused intermittent 403s during runbook impersonation?",
                   ("dsid_97efd1c5b1e84fccbaea4f9864ed7ace",),
                   ("owner_id claim mismatch", "session-store contention")),
    EvaluationCase("T6", "How are cached and retried tokens treated in usage billing, and how do disputes and credits work?",
                   ("dsid_c52c609c0cdf4211a7e8c57bb1da72e4",),
                   ("caching treatment", "retries and idempotency", "dispute window", "credits and refunds")),
    EvaluationCase("T7", "What rollback event does the econ-smith prescriptor emit on failed rollout health checks?",
                   ("dsid_eb5cef02ab9b469f9d4bd5cf1b6c6f85",),
                   ("suggestion.rollback event", "rollout health snapshots")),
    EvaluationCase("T8", "What latency, throughput, quality, and stability gates define BlueHarbor POC acceptance?",
                   ("dsid_5043be58c708446084c2bca8eb55b31d",),
                   ("p95 latency", "sustained tokens per second", "quality regression", "two-hour burst")),
)

EVALUATION = (
    EvaluationCase("E1", "How does the microbench quant cost sampler compute cost per 1k tokens?",
                   ("dsid_b48623bfbaf146e4ba150f2033c9915b",),
                   ("effective batch throughput", "GPU hourly cost", "multiply by 1000")),
    EvaluationCase("E2", "Which telemetry and rollout safeguards govern dynamic midburst slice reservations?",
                   ("dsid_9176c95ed91945db99211f421abd7f5f",),
                   ("slice grants and evictions", "utilization correlation", "staged rollout")),
    EvaluationCase("E3", "What uplift discounts and co-term date were proposed for AcuHealth?",
                   ("dsid_cc2a1f3cb5d34abea8d2758ff4e78929",),
                   ("12 percent uplift discount", "15 percent co-term discount", "2027-12-31")),
    EvaluationCase("E4", "What security controls and pilot steps were requested for Amberwood Financial onboarding?",
                   ("dsid_74428126ce7d4e53b9def9c763a06d2c",),
                   ("KMS and audit trails", "SSO and residency", "two-week Dedicated trial")),
    EvaluationCase("E5", "What automatic rollback thresholds does the Optimize autotune safety runbook propose?",
                   ("dsid_3ddacdd9debe42cfb510a1dd6a456486",),
                   ("cohort p99 increase", "error-rate increase")),
    EvaluationCase("E6", "How does route-policy v3 preserve SDK compatibility and cost attribution during migration?",
                   ("dsid_a96523f3844c4e79aa6980a0b5455e5e",),
                   ("dual-format parsing", "legacy versus v3 telemetry", "per-token attribution")),
    EvaluationCase("E7", "What p95 latency target did Orchid Tech set for its Optimize workload?",
                   ("dsid_99f2860c820046a88f42a88704da1367",),
                   ("less than 200 milliseconds",)),
    EvaluationCase("E8", "What triggers the QuantaHealth dashboard panel edit failure, and what workaround restored editing?",
                   ("dsid_6a480623247c4f7b8d35f121a5a68886",),
                   ("X-Trace-Token over 128 bytes", "truncate the header")),
)

ANCHORS = {
    "T1": (("dsid_636a160035574dc9a5b18bd077abd515", "last_successful_seq"),),
    "T2": (("dsid_5611f05242ae4e6b9ae68d3c3e91bd54", "Median latency jumped"),
           ("dsid_0c1f1c83e8d44d2fa3a9f6c7b2d7b9f1", "autoscaler policy update")),
    "T3": (("dsid_0a7fb946ea634e1583cc85aac15a5016", "Which SDK and version?"),),
    "T4": (("dsid_0c1f1c83e8d44d2fa3a9f6c7b2d7b9f1", "degraded driver state"),),
    "T5": (("dsid_97efd1c5b1e84fccbaea4f9864ed7ace", "owner_id_mismatch"),),
    "T6": (("dsid_c52c609c0cdf4211a7e8c57bb1da72e4", "Caching treatment"),
           ("dsid_c52c609c0cdf4211a7e8c57bb1da72e4", "Retries and idempotency"),
           ("dsid_c52c609c0cdf4211a7e8c57bb1da72e4", "Dispute window")),
    "T7": (("dsid_eb5cef02ab9b469f9d4bd5cf1b6c6f85", "suggestion.rollback"),),
    "T8": (("dsid_5043be58c708446084c2bca8eb55b31d", "95th percentile generation latency"),
           ("dsid_5043be58c708446084c2bca8eb55b31d", "automated delta <= 3%")),
    "E1": (("dsid_b48623bfbaf146e4ba150f2033c9915b", "cost_per_1k_tokens = token_cost_hour * 1000"),),
    "E2": (("dsid_9176c95ed91945db99211f421abd7f5f", "midburst.slice_grants"),
           ("dsid_9176c95ed91945db99211f421abd7f5f", "developer canary")),
    "E3": (("dsid_cc2a1f3cb5d34abea8d2758ff4e78929", "12% uplift discount"),
           ("dsid_cc2a1f3cb5d34abea8d2758ff4e78929", "2027-12-31")),
    "E4": (("dsid_74428126ce7d4e53b9def9c763a06d2c", "2x-GPU Dedicated trial"),
           ("dsid_74428126ce7d4e53b9def9c763a06d2c", "KMS integration")),
    "E5": (("dsid_3ddacdd9debe42cfb510a1dd6a456486", "cohort p99 increase > 20%"),
           ("dsid_3ddacdd9debe42cfb510a1dd6a456486", "error rate increase > 1%")),
    "E6": (("dsid_a96523f3844c4e79aa6980a0b5455e5e", "both forms for at least a full release cycle"),
           ("dsid_a96523f3844c4e79aa6980a0b5455e5e", "per-token cost attribution")),
    "E7": (("dsid_99f2860c820046a88f42a88704da1367", "95th percentile latencies <200ms"),),
    "E8": (("dsid_6a480623247c4f7b8d35f121a5a68886", "X-Trace-Token"),
           ("dsid_6a480623247c4f7b8d35f121a5a68886", "<=128 bytes")),
}


def verify_v12_sets(documents):
    excluded = set(TARGET_IDS) | {doc_id for case in HELDOUT_CASES + HELDOUT_CASES_V11
                                  for doc_id in case.expected_doc_ids}
    eligible = [doc for doc in documents if doc.doc_id not in excluded and len(doc.content) > 2500]
    eligible.sort(key=lambda doc: sha256(("EAR-7-v12-split-v1:" + doc.doc_id).encode()).hexdigest())
    selected = [case.expected_doc_ids[0] for case in DEVELOPMENT + EVALUATION]
    if selected != [doc.doc_id for doc in eligible[:16]]:
        raise ValueError("V12 development/evaluation split changed")
    by_id = {doc.doc_id: doc for doc in documents}
    for case in DEVELOPMENT + EVALUATION:
        for doc_id, anchor in ANCHORS[case.label]:
            if anchor not in by_id[doc_id].content:
                raise ValueError(f"Missing V12 {case.label} source anchor: {anchor}")
