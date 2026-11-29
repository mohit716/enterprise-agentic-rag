"""EAR-7 V13 development and frozen untouched evaluation questions.

E7/T1 and the BlueHarbor gap are prior development cases. New source-backed
evaluation cases use positions 16..23 of the same deterministic eligible-doc
ordering used in V12. Two invented identifiers absent from the corpus probe
explicit insufficient-evidence handling. Scoring IDs/anchors never enter RAG.
"""

from __future__ import annotations

from hashlib import sha256

from scripts.evaluate_chunks_v5 import EvaluationCase, TARGET_IDS
from scripts.heldout_v9 import HELDOUT_CASES
from scripts.heldout_v11 import HELDOUT_CASES_V11
from scripts.v12_sets import DEVELOPMENT as V12_DEV, EVALUATION as V12_EVAL


DEVELOPMENT = (
    next(case for case in V12_EVAL if case.label == "E7"),
    next(case for case in V12_DEV if case.label == "T1"),
    EvaluationCase("U0", "What exact numeric error-rate threshold must BlueHarbor meet over the 48-hour rolling POC window?",
                   (), ("No numeric threshold is stated in the indexed BlueHarbor plan",)),
)

EVALUATION = (
    EvaluationCase("J1", "What steady and burst throughput and latency targets did Quantis Edge set for Dedicated?",
                   ("dsid_bcf22ca320c4465c935065bae3902e45",),
                   ("12 QPS steady", "100-140 QPS bursts", "p95 at most 250ms", "p99 at most 600ms")),
    EvaluationCase("J2", "What do the staged token coordinator and KV coalescer change in prefill/decode handoff?",
                   ("dsid_ef2579d26cf2477686df8d5c4c5393b0",),
                   ("token-window handoff", "deduplicated KV prefetch")),
    EvaluationCase("J3", "What copy deadline and delivery risks did the QBR slate review raise?",
                   ("dsid_acee689605e347beb279ea050e9be1db",),
                   ("November 24 final copy", "top delivery risks and owners")),
    EvaluationCase("J4", "Which transcript retention and residency options were proposed to Vireo after the demo?",
                   ("dsid_8b3ee5ce44e7460aa547a7c6a9ee4e2b",),
                   ("zero retention", "seven-day rolling redacted logs", "US-only GCP")),
    EvaluationCase("J5", "What four friction points did customers report about the RAG and Agents Quickstart Templates?",
                   ("dsid_e7b3e317d78d486797ee02aa08426f4f",),
                   ("OTel setup", "streaming disconnects", "concurrency 429s", "agent terminology and tool schema")),
    EvaluationCase("J6", "What response contract does the gateway use when residency policy blocks a request?",
                   ("dsid_ae455bffe226412c9973991ef2d34a72",),
                   ("HTTP 409", "stable error code and type", "decision ID")),
    EvaluationCase("J7", "Which upgrade paths and owner roles does the Upgrade Orchestration Playbook cover?",
                   ("dsid_1020363580284300b1ff55b1e6d60a15",),
                   ("Hosted to Dedicated", "Dedicated to Private", "CSA, Solutions Eng, Sales, Finance/Legal")),
    EvaluationCase("J8", "Which tool-calling and private deployment concerns did Helm Labs raise in its demo?",
                   ("dsid_0911d506a34149ab874a4287001117e5",),
                   ("schema enforcement", "private deployment", "KMS and SOC2")),
    EvaluationCase("J9", "What is the documented RPO target for Chronos-QX-999?",
                   (), ("Chronos-QX-999 is absent from the indexed corpus",)),
    EvaluationCase("J10", "Which team owns the production rollback of Helios-Vault-Z9?",
                   (), ("Helios-Vault-Z9 is absent from the indexed corpus",)),
)

ANCHORS = {
    "E7": (("dsid_99f2860c820046a88f42a88704da1367", "95th percentile latencies <200ms"),),
    "T1": (("dsid_636a160035574dc9a5b18bd077abd515", "last_successful_seq"),),
    "U0": (),
    "J1": (("dsid_bcf22ca320c4465c935065bae3902e45", "p95 latency <= 250ms"),
           ("dsid_bcf22ca320c4465c935065bae3902e45", "100-140 QPS")),
    "J2": (("dsid_ef2579d26cf2477686df8d5c4c5393b0", "default 32 tokens"),
           ("dsid_ef2579d26cf2477686df8d5c4c5393b0", "deduplicates overlapping KV prefetch")),
    "J3": (("dsid_acee689605e347beb279ea050e9be1db", "2026-11-24"),),
    "J4": (("dsid_8b3ee5ce44e7460aa547a7c6a9ee4e2b", "0-retention mode"),
           ("dsid_8b3ee5ce44e7460aa547a7c6a9ee4e2b", "7-day rolling logs")),
    "J5": (("dsid_e7b3e317d78d486797ee02aa08426f4f", "OTel collector/exporter config"),
           ("dsid_e7b3e317d78d486797ee02aa08426f4f", "default concurrency causing 429s")),
    "J6": (("dsid_ae455bffe226412c9973991ef2d34a72", "HTTP 409"),
           ("dsid_ae455bffe226412c9973991ef2d34a72", "residency.decision_id")),
    "J7": (("dsid_1020363580284300b1ff55b1e6d60a15", "Hosted -> Dedicated"),
           ("dsid_1020363580284300b1ff55b1e6d60a15", "Dedicated -> Private")),
    "J8": (("dsid_0911d506a34149ab874a4287001117e5", "schema enforcement"),
           ("dsid_0911d506a34149ab874a4287001117e5", "Private deployment")),
    "J9": (), "J10": (),
}


def verify_v13_sets(documents):
    excluded = set(TARGET_IDS) | {doc_id for case in HELDOUT_CASES + HELDOUT_CASES_V11
                                  for doc_id in case.expected_doc_ids}
    eligible = [doc for doc in documents if doc.doc_id not in excluded and len(doc.content) > 2500]
    eligible.sort(key=lambda doc: sha256(("EAR-7-v12-split-v1:" + doc.doc_id).encode()).hexdigest())
    if [case.expected_doc_ids[0] for case in EVALUATION[:8]] != [doc.doc_id for doc in eligible[16:24]]:
        raise ValueError("V13 untouched evaluation split changed")
    by_id = {doc.doc_id: doc for doc in documents}
    for case in DEVELOPMENT + EVALUATION:
        for doc_id, anchor in ANCHORS[case.label]:
            if anchor not in by_id[doc_id].content:
                raise ValueError(f"Missing V13 {case.label} source anchor: {anchor}")
    if any(term.casefold() in (doc.title + " " + doc.content).casefold()
           for doc in documents for term in ("Chronos-QX-999", "Helios-Vault-Z9")):
        raise ValueError("An unanswerable probe identifier unexpectedly exists in corpus")
