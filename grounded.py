"""Check answer claims against a supplied reference using passage equality."""

import argparse
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Literal


LIST_MARKER = re.compile(r"(?:[-*+•]|[0-9]+[.)])[ \t]+")
SENTENCE_END = re.compile(r"""[.!?]+["'”’)\]]*(?=\s|$)""")
FINAL_PERIOD = re.compile(r"(?<!\.)\.$")
HAS_DIGIT = re.compile(r"\d")
ENDS_WITH_DIGIT = re.compile(r"\d[)\]}'\",!?]*$")


@dataclass(frozen=True)
class ClaimVerdict:
    claim: str
    verdict: Literal["Supported", "Unsupported"]
    evidence: str | None = None


def _split_block(block: str) -> Iterator[str]:
    marker = LIST_MARKER.match(block)
    content_start = marker.end() if marker else 0
    passage_start = 0
    for boundary in SENTENCE_END.finditer(block, content_start):
        yield block[passage_start:boundary.end()].strip()
        passage_start = boundary.end()
    remaining = block[passage_start:].strip()
    if remaining:
        yield remaining


def _split_passages(text: str) -> Iterator[str]:
    lines = []
    for line in text.splitlines(keepends=True):
        blank = not line.strip()
        if blank or LIST_MARKER.match(line.lstrip()):
            yield from _split_block("".join(lines).strip())
            lines.clear()
        if not blank:
            lines.append(line)
    yield from _split_block("".join(lines).strip())


def _normalize(passage: str) -> str:
    content = LIST_MARKER.sub("", passage, count=1)
    content = FINAL_PERIOD.sub("", content)
    normalized = []
    follows_number = False
    for word in content.split():
        # Keep attached and space-separated quantity units case-sensitive.
        normalized.append(word if follows_number or HAS_DIGIT.search(word) else word.lower())
        follows_number = bool(ENDS_WITH_DIGIT.search(word))
    return " ".join(normalized)


def check_grounding(reference_text: str, answer_text: str) -> list[ClaimVerdict]:
    """Return claims in answer order with the first matching reference passage."""
    evidence_by_passage = {}
    for passage in _split_passages(reference_text):
        normalized = _normalize(passage)
        if normalized:
            evidence_by_passage.setdefault(normalized, passage)

    verdicts = []
    for claim in _split_passages(answer_text):
        evidence = evidence_by_passage.get(_normalize(claim))
        if evidence is None:
            verdicts.append(ClaimVerdict(claim, "Unsupported"))
        else:
            verdicts.append(ClaimVerdict(claim, "Supported", evidence))
    return verdicts


# Codex-drafted examples for the take-home demo.
_DEADLINE = "Customers may return unopened items within 30 days of delivery."
_RECEIPT = "A receipt is required for every return."
_DEMO_REFERENCE = f"{_DEADLINE} {_RECEIPT}"
_DEMO_EXAMPLES = (
    ("Supported", _RECEIPT),
    ("Unsupported", "Customers may return unopened items within 60 days of delivery."),
    ("Mixed", f"{_DEADLINE} Return shipping is free."),
)


def _print_verdicts(verdicts: list[ClaimVerdict]) -> None:
    for index, result in enumerate(verdicts, start=1):
        print(f"{index}. {result.verdict}: {result.claim}")
        if result.evidence is None:
            print("   No matching passage in the supplied reference.")
        else:
            print(f'   Evidence: "{result.evidence}"')


def _run_demo() -> None:
    for index, (label, answer) in enumerate(_DEMO_EXAMPLES, start=1):
        if index > 1:
            print()
        print(f"Example {index}: {label}")
        print(f"Reference:\n{_DEMO_REFERENCE}\n\nAnswer:\n{answer}\n")
        _print_verdicts(check_grounding(_DEMO_REFERENCE, answer))


def _read_input(path: Path, label: str) -> str:
    try:
        content = path.read_text(encoding="utf-8-sig")
    except FileNotFoundError as error:
        raise ValueError(f"{label} file does not exist: {path}") from error
    except UnicodeDecodeError as error:
        raise ValueError(f"{label} file is not valid UTF-8: {path}") from error
    except OSError as error:
        raise ValueError(f"Cannot read {label.lower()} file {path}: {error.strerror}") from error
    if not content.strip():
        raise ValueError(f"{label} file is empty: {path}")
    return content


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="run the three built-in examples")
    parser.add_argument("--reference", type=Path, metavar="FILE", help="UTF-8 reference text")
    parser.add_argument("--answer", type=Path, metavar="FILE", help="UTF-8 answer text")
    args = parser.parse_args()

    if args.demo:
        if args.reference is not None or args.answer is not None:
            parser.error("use --demo on its own")
        _run_demo()
        return

    if args.reference is None or args.answer is None:
        parser.error("provide --demo or both --reference and --answer")
    try:
        reference = _read_input(args.reference, "Reference")
        answer = _read_input(args.answer, "Answer")
    except ValueError as error:
        parser.error(str(error))

    _print_verdicts(check_grounding(reference, answer))


if __name__ == "__main__":
    main()
