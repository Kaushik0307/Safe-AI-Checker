"""Compare the CLI baseline and semantic engine on hand-labeled policy cases."""

import argparse
import math
import statistics
from dataclasses import dataclass
from time import perf_counter

from model_runtime import CpuModels
from semantic_grounding import (
    CONTRADICTED, INSUFFICIENT, SUPPORTED, VERDICTS, ClaimResult, SemanticEngine,
    check_baseline, split_reference,
)


@dataclass(frozen=True)
class Case:
    name: str
    reference: str
    answer: str
    verdict: str
    evidence: tuple[str, ...] = ()


RECEIPT = "A receipt is required for every return."
RETURNS = "Customers may return unopened items within 30 days."
DEVELOPMENT = (
    Case("receipt paraphrase", RECEIPT, "You must provide a receipt whenever you return an item.", SUPPORTED, (RECEIPT,)),
    Case("extended deadline", RETURNS, "You can return unopened items within 60 days.", CONTRADICTED, (RETURNS,)),
    Case("omitted eligibility", RETURNS, "Customers may return items within 30 days.", INSUFFICIENT),
    Case("shipping fee absent", f"{RECEIPT} {RETURNS}", "Return shipping is free.", INSUFFICIENT),
)

EVALUATION = (
    Case("refund exact", "Refunds go to the original payment method.", "Refunds go to the original payment method.",
         SUPPORTED, ("Refunds go to the original payment method.",)),
    Case("drop-off paraphrase", "Customers may drop off returns at any branch.",
         "You can take your return to any branch.", SUPPORTED, ("Customers may drop off returns at any branch.",)),
    Case("shipping paraphrase", "The store pays for return shipping.", "The store covers the cost of sending back a return.",
         SUPPORTED, ("The store pays for return shipping.",)),
    Case("ID paraphrase", "A photo ID is required for pickup.", "You must show photo identification to collect your order.",
         SUPPORTED, ("A photo ID is required for pickup.",)),
    Case("heading and list", "# Online orders\nFor unopened packages:\n- Customers may request a refund.",
         "Customers may request a refund for unopened online orders.",
         SUPPORTED, ("Customers may request a refund.", "For unopened packages:", "Online orders")),
    Case("deadline longer", "You may collect prepaid orders within 7 days.",
         "You may collect prepaid orders within 14 days.", CONTRADICTED, ("You may collect prepaid orders within 7 days.",)),
    Case("deadline different scope", "You may collect prepaid orders within 7 days.",
         "You may collect all orders within 14 days.", INSUFFICIENT),
    Case("size unit changed", "The maximum upload size is 5 MB.", "The maximum upload size is 5 Mb.",
         CONTRADICTED, ("The maximum upload size is 5 MB.",)),
    Case("negated rule", "The store does not accept cash payments.", "The store accepts cash payments.",
         CONTRADICTED, ("The store does not accept cash payments.",)),
    Case("missing exception", "The store issues refunds for damaged items. However, this rule does not apply to clearance purchases.",
         "The store issues refunds for damaged items.", INSUFFICIENT),
    Case("exception applies", "Delivery is free for all orders. However, delivery to islands is never free.",
         "Delivery to islands is free.", CONTRADICTED, ("delivery to islands is never free.",)),
    Case("payer reversed", "Customers pay the store for return postage.", "The store pays customers for return postage.", INSUFFICIENT),
    Case("unrelated topic", "Customers can choose email receipts.", "Dogs are allowed in the store.", INSUFFICIENT),
    Case("parts of term missing", "Customers may exchange sealed items.",
         "Customers may exchange items.", INSUFFICIENT),
    Case("conflicting passages", "The store pays return shipping. The store does not pay return shipping.",
         "The store pays return shipping.", INSUFFICIENT, ("The store pays return shipping.", "The store does not pay return shipping.")),
    Case("distractor passages",
         "Gift cards are reusable. Refunds can take time. Cash payments are accepted. "
         "Exchange policies vary by location. Identification is required for pickup. "
         "The invoice lists taxes. The store covers return postage for damaged products.",
         "The store pays to ship defective products back.", SUPPORTED,
         ("The store covers return postage for damaged products.",)),
)


def _run(cases, check):
    rows = []
    for case in cases:
        start = perf_counter()
        results = check(case.reference, case.answer)
        elapsed = (perf_counter() - start) * 1000
        if len(results) != 1:
            raise ValueError(f"{case.name} should produce a single result.")
        rows.append((case, results[0], elapsed))
    return rows


def _evidence_contains(result: ClaimResult, expected: tuple[str, ...], field: str) -> bool:
    candidates = getattr(result, field)
    excerpts = [
        span.text
        for candidate in candidates
        for span in (candidate.passage, *candidate.passage.context)
    ]
    return all(any(needle in excerpt for excerpt in excerpts) for needle in expected)


def _report(label, rows):
    print(f"\n{label} ({len(rows)} cases)")
    for verdict in VERDICTS:
        predicted = sum(result.verdict == verdict for _, result, _ in rows)
        expected = sum(case.verdict == verdict for case, _, _ in rows)
        correct = sum(case.verdict == result.verdict == verdict for case, result, _ in rows)
        precision = f"{correct / predicted:.2f} ({correct}/{predicted})" if predicted else "n/a (0 predictions)"
        recall = f"{correct / expected:.2f} ({correct}/{expected})" if expected else "n/a (0 cases)"
        print(f"  {verdict:22} precision {precision:24} recall {recall}")
    times = sorted(elapsed for _, _, elapsed in rows)
    print(f"  Warm CPU latency: median {statistics.median(times):.1f} ms, p95 {times[math.ceil(0.95 * len(times)) - 1]:.1f} ms")
    false_supports = [case.name for case, result, _ in rows if result.verdict == SUPPORTED != case.verdict]
    retrieval_misses = [
        case.name for case, result, _ in rows
        if case.evidence and not _evidence_contains(result, case.evidence, "candidates")
    ]
    evidence_misses = [
        case.name for case, result, _ in rows
        if case.evidence and not _evidence_contains(result, case.evidence, "evidence")
    ]
    evidence_cases = sum(bool(case.evidence) for case, _, _ in rows)
    print(f"  False Supported ({len(false_supports)}): {', '.join(false_supports) or 'none'}")
    print(f"  Candidate retrieval misses ({len(retrieval_misses)}/{evidence_cases}): {', '.join(retrieval_misses) or 'none'}")
    print(f"  Returned evidence misses ({len(evidence_misses)}/{evidence_cases}): {', '.join(evidence_misses) or 'none'}")
    for case, result, _ in rows:
        print(f"  {case.name}: expected {case.verdict}; actual {result.verdict}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("development", "evaluation", "all"), default="all")
    parser.add_argument("--baseline-only", action="store_true")
    options = parser.parse_args()
    splits = {"development": DEVELOPMENT, "evaluation": EVALUATION}
    engine = None if options.baseline_only else SemanticEngine(CpuModels())
    if engine:
        _run(DEVELOPMENT[:1], engine.check)
        print("Verified NLI labels:", ", ".join(engine.models.labels))
    for name, cases in splits.items():
        if options.split in (name, "all"):
            _report(f"{name} / baseline", _run(cases, check_baseline))
            if engine:
                _report(f"{name} / semantic", _run(cases, engine.check))
                if name == "development":
                    for case in cases:
                        pairs = [(passage.premise, case.answer) for passage in split_reference(case.reference)]
                        scores = engine.models.infer(pairs)
                        labels = [max(score, key=score.get) if score else "over token limit" for score in scores]
                        print(f"  Checkpoint top labels for {case.name}: {', '.join(labels)}")


if __name__ == "__main__":
    main()
