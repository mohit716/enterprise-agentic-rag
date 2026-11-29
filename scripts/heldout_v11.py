"""Frozen, previously unused EAR-7 evaluation questions over the 212-doc corpus.

Eligible documents exclude the three original target documents and all eight
V9 held-out documents. The first eight remaining documents with more than
2500 content characters are selected by SHA-256('EAR-7-heldout-v1:' + doc_id).
Labels below are evaluation-only; the agent never receives IDs or anchors.
"""

from __future__ import annotations

from hashlib import sha256

from scripts.evaluate_chunks_v5 import EvaluationCase, TARGET_IDS
from scripts.heldout_v9 import HELDOUT_CASES


HELDOUT_CASES_V11 = (
    EvaluationCase("N1", "For FinBank Private, what interim backup and DR package was sent, what are its support, secret-handling, and KMS boundaries, and what clarifications remain?",
                   ("dsid_36ffc3c8a15a4e5fa4ccebfdf00848d9",),
                   ("Confluence runbooks plus cover note sent", "restore first run with Redwood assistance", "no plaintext secrets by default and KMS fail closed", "RPO/RTO and secret wording requested")),
    EvaluationCase("N2", "Why did delegated-access requests intermittently return 403 during auth-proxy churn, and what immediate and durable mitigations were proposed?",
                   ("dsid_e921473889a34b54be95b16bfe047129",),
                   ("CSRF cache miss during memcached eviction and pod churn", "Electron transient retry", "durable CSRF storage or double-submit cookie", "metrics and HPA/eviction tuning")),
    EvaluationCase("N3", "For Hosted API 429 incidents, how does enterprise versus best-effort overload shedding affect availability SLOs, and how should Support automation guide triage of quota confusion?",
                   ("dsid_49fa5cfd95624dbeb6eaa535f9959470", "dsid_5a28f95ede684daa8b1532f02e825769"),
                   ("enterprise overload 429 counts unavailable", "best-effort overload 429 excluded", "quota 429 excluded", "known-issues prompt and workaround link, not forced resolution")),
    EvaluationCase("N4", "What Dedicated latency, throughput, and residency targets did SummitForge set, and which GPU sizing, quantization, and SLA terms were still blockers?",
                   ("dsid_1275ce89a907409fa7018d46634063ce",),
                   ("p95 120ms short chat and 300ms long context", "180 requests/sec and 4000 rerank sequences/min", "EU residency for 30 percent", "6x versus 8x sizing, quantization and credits unresolved")),
    EvaluationCase("N5", "For ClearEdge's final pilot terms, specify weekly invoice delivery, the exact PO fingerprint rule and placement, payment terms, and how reissued invoices are named.",
                   ("dsid_d93aed75845e4a0b8126a80d8a7a5a41",),
                   ("Tuesday 07:00 PT SFTP delivery", "SHA-256 of PO_NUMBER|PO_LINE_UUID", "header PO and line UUID/fingerprint", "Net 30 or optional 1% 10 Net 30", "REV suffix on reissue")),
    EvaluationCase("N6", "When nightly eval batches show sustained GPU memory pressure or a suspected leak, what should on-call inspect, when should they escalate, and how should they contain and safely roll back?",
                   ("dsid_e599b24397d14f85a0de7b23fdda8e6d",),
                   ("30 minutes above 85 percent memory", "pod and node diagnostics", "three nights or failed auto-heal escalation", "disable new runs and scale parallelism", "fallback artifact and smoke validation")),
    EvaluationCase("N7", "What caused the sampling top-k drift after randstate pooling, which ablations distinguished it from quantization, and what fix and regression guard were planned?",
                   ("dsid_e7927b6260e349c6b04eebd8f8179495",),
                   ("same base RNG and wrong offset", "revert, temperature/top-k, float32 ablations", "per-sample request-ID offset", "KL or top-k histogram guard")),
    EvaluationCase("N8", "For the Support Jira automation rollout, what required triage fields, reminder deduplication, sensitive-ticket suppression, and staged enforcement are specified?",
                   ("dsid_5a28f95ede684daa8b1532f02e825769",),
                   ("customer tier, region, model and impact plus request/timestamp/repro", "one reminder per ticket per hour", "security-sensitive and customer-sensitive suppression", "48-hour dry run before enforcement")),
)


ANCHORS_V11 = {
    "N1": (("dsid_36ffc3c8a15a4e5fa4ccebfdf00848d9", "Sent interim runbook package"),
           ("dsid_36ffc3c8a15a4e5fa4ccebfdf00848d9", "backups must be encrypted at rest"),
           ("dsid_36ffc3c8a15a4e5fa4ccebfdf00848d9", "RPO/RTO targets")),
    "N2": (("dsid_e921473889a34b54be95b16bfe047129", "csrf cache-miss"),
           ("dsid_e921473889a34b54be95b16bfe047129", "request-level retry in Electron"),
           ("dsid_e921473889a34b54be95b16bfe047129", "double-submit cookie pattern")),
    "N3": (("dsid_49fa5cfd95624dbeb6eaa535f9959470", "429` due to *overload shedding/admission control* counts as **unavailable**"),
           ("dsid_49fa5cfd95624dbeb6eaa535f9959470", "Quota/rate-limit 429s are not counted"),
           ("dsid_5a28f95ede684daa8b1532f02e825769", "Known-issues index prompt")),
    "N4": (("dsid_1275ce89a907409fa7018d46634063ce", "p95 <= 120ms"),
           ("dsid_1275ce89a907409fa7018d46634063ce", "EU data residency required for 30%"),
           ("dsid_1275ce89a907409fa7018d46634063ce", "6x A100-80GB pool vs 8x")),
    "N5": (("dsid_d93aed75845e4a0b8126a80d8a7a5a41", "Tuesdays by 07:00 PT"),
           ("dsid_d93aed75845e4a0b8126a80d8a7a5a41", "PO_NUMBER|PO_LINE_UUID"),
           ("dsid_d93aed75845e4a0b8126a80d8a7a5a41", "append `-REV1`, `-REV2`")),
    "N6": (("dsid_e599b24397d14f85a0de7b23fdda8e6d", ">30m sustained GPU memory pressure above 85%"),
           ("dsid_e599b24397d14f85a0de7b23fdda8e6d", "repeated job failures for 3 consecutive nights"),
           ("dsid_e599b24397d14f85a0de7b23fdda8e6d", "Scale down parallelism")),
    "N7": (("dsid_e7927b6260e349c6b04eebd8f8179495", "same base rng"),
           ("dsid_e7927b6260e349c6b04eebd8f8179495", "float32 logits (current)"),
           ("dsid_e7927b6260e349c6b04eebd8f8179495", "per-sample offset derived from unique request id")),
    "N8": (("dsid_5a28f95ede684daa8b1532f02e825769", "no more than 1 reminder per ticket per hour"),
           ("dsid_5a28f95ede684daa8b1532f02e825769", "security-sensitive or customer-sensitive"),
           ("dsid_5a28f95ede684daa8b1532f02e825769", "48-hour dry run")),
}


def verify_heldout_v11(documents):
    excluded = set(TARGET_IDS) | {case.expected_doc_ids[0] for case in HELDOUT_CASES}
    eligible = [doc for doc in documents if doc.doc_id not in excluded and len(doc.content) > 2500]
    ordered = sorted(eligible, key=lambda doc: sha256(
        ("EAR-7-heldout-v1:" + doc.doc_id).encode()).hexdigest())
    selected = [doc.doc_id for doc in ordered[:8]]
    expected = [case.expected_doc_ids[0] for case in HELDOUT_CASES_V11]
    if selected != expected:
        raise ValueError("V11 held-out document selection changed")
    by_id = {doc.doc_id: doc for doc in documents}
    result = {}
    for case in HELDOUT_CASES_V11:
        spans = []
        for doc_id, label in ANCHORS_V11[case.label]:
            content = by_id[doc_id].content
            start = content.find(label)
            if start < 0:
                raise ValueError(f"Missing frozen {case.label} source anchor: {label}")
            spans.append({"doc_id": doc_id, "label": label,
                          "start": start, "end": start + len(label)})
        result[case.label] = spans
    return result
