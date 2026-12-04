"""Evaluate issue-register claims against typed rows and recorded timestamps."""

import re
from dataclasses import dataclass
from datetime import datetime, timedelta

from semantic_grounding import (
    CONTRADICTED, INSUFFICIENT, SUPPORTED, Candidate, ClaimResult, Passage, Span, split_claims,
)


COUNT = re.compile(
    r"(?:(?:the )?total (?:number of )?issues (?:is|are|was|were) "
    r"|there (?:are|were) )(\d+)(?: issues)?(?: in total)?", re.I,
)
ALL_CLOSED = re.compile(
    r"all (?:the )?(?:listed )?issues (?:has been|have been|are|were) (?:resolved|closed)", re.I,
)
MOST_WITHIN_DAY = re.compile(
    r"(?:the resolution (?:also )?happened mostly in one day after (?:the )?response"
    r"|most (?:of the )?issues (?:were|are) (?:closed|resolved) within (?:24 hours|one day) "
    r"(?:of|after) (?:the )?response)", re.I,
)
DASHBOARD_OPEN = re.compile(
    r"(?:(?:there (?:are|were) (?:still )?)?(?:some )?dashboard issues "
    r"(?:left(?: open)?|remain(?: open)?|are (?:still )?open))", re.I,
)
HEADERS = {
    "id": r"^(?:sr\.?\s*(?:no|number)|issue\s*(?:id|number)|ticket\s*(?:id|number))\b",
    "description": r"^(?:issue description|description|issue summary)\b",
    "response": r"^(?:response|responded)(?:\s+date(?:\s+&\s+time)?|\s+at)\b",
    "closed": r"^(?:closed|closure|resolved|resolution)(?:\s+date(?:\s+&\s+time)?|\s+at)\b",
}


@dataclass(frozen=True)
class Issue:
    description: str
    response: datetime | None
    closed: datetime | None
    source: Span


@dataclass(frozen=True)
class Register:
    header: Span
    issues: list[Issue]


def _timestamp(value: str) -> datetime | None:
    for layout in ("%d-%m-%Y %H.%M", "%d-%m-%Y %H:%M", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            return datetime.strptime(value, layout)
        except ValueError:
            pass
    return None


def _columns(cells: list[str]) -> dict[str, int]:
    columns = {}
    for field, pattern in HEADERS.items():
        matching = [index for index, cell in enumerate(cells) if re.match(pattern, cell, re.I)]
        if len(matching) != 1:
            return {}
        columns[field] = matching[0]
    return columns


def _find_register(reference: str) -> Register | None:
    header = None
    issues = []
    identifiers = set()
    offset = 0
    for raw_line in reference.splitlines(keepends=True):
        line = raw_line.rstrip("\r\n")
        source = Span(line, offset, offset + len(line))
        offset += len(raw_line)
        if not line.strip():
            continue
        cells = [cell.strip() for cell in line.split("|")]
        found = _columns(cells) if len(cells) >= 4 else {}
        if found:
            if header is not None:
                # Two registers require an explicit choice of reporting scope.
                return None
            header, columns, width = source, found, len(cells)
        elif header is not None:
            if len(cells) != width:
                return None
            identifier = cells[columns["id"]]
            description = cells[columns["description"]]
            if not identifier or not description or identifier in identifiers:
                return None
            identifiers.add(identifier)
            issues.append(Issue(
                description, _timestamp(cells[columns["response"]]),
                _timestamp(cells[columns["closed"]]), source,
            ))
    return Register(header, issues) if header is not None and issues else None


def _evidence(header: Span, issues: list[Issue]) -> tuple[Candidate, ...]:
    spans = [header, *(issue.source for issue in issues)]
    return tuple(
        Candidate(Passage(f"p{span.start}", span.text, span.start, span.end), index, "register evidence")
        for index, span in enumerate(spans, 1)
    )


def _evaluate(register: Register, claim: Span) -> ClaimResult | None:
    text = " ".join(claim.text.strip(" .!?").split())
    issues = register.issues
    total = len(issues)
    sample = [issues[0], issues[-1]] if total > 1 else issues
    if count := COUNT.fullmatch(text):
        verdict = SUPPORTED if int(count[1]) == total else CONTRADICTED
        explanation = f"The register contains {total} issue records with distinct identifiers."
    elif ALL_CLOSED.fullmatch(text):
        dated = [issue for issue in issues if issue.closed is not None]
        verdict = SUPPORTED if len(dated) == total else INSUFFICIENT
        explanation = f"{len(dated)} of {total} issue records have a recorded closure timestamp."
        if len(dated) != total:
            sample = [issue for issue in issues if issue.closed is None][:3]
    elif MOST_WITHIN_DAY.fullmatch(text):
        elapsed = [
            issue.closed - issue.response
            for issue in issues if issue.closed is not None and issue.response is not None
        ]
        valid = [delay for delay in elapsed if delay >= timedelta(0)]
        on_time = sum(delay <= timedelta(hours=24) for delay in valid)
        verdict = INSUFFICIENT if len(valid) < total else (
            SUPPORTED if on_time * 2 > total else CONTRADICTED
        )
        explanation = (
            f"{on_time} of {len(valid)} issues with comparable timestamps closed within 24 hours "
            f"of the recorded response. The register lists {total} issues."
        )
        sample = [issue for issue in issues if issue.closed and issue.response
                  and issue.closed - issue.response > timedelta(hours=24)][:3] or sample
    elif DASHBOARD_OPEN.fullmatch(text):
        dashboard = [issue for issue in issues if re.search(r"\bdashboards?\b", issue.description, re.I)]
        dated = sum(issue.closed is not None for issue in dashboard)
        verdict = CONTRADICTED if dashboard and dated == len(dashboard) else INSUFFICIENT
        explanation = (
            f"{dated} of {len(dashboard)} issue descriptions mentioning dashboards have a recorded "
            "closure timestamp. This check covers the supplied register."
        )
        sample = dashboard[:3]
    else:
        return None
    return ClaimResult(claim, verdict, explanation, _evidence(register.header, sample))


def check_issue_register(reference: str, answer: str) -> dict[int, ClaimResult]:
    register = _find_register(reference)
    if register is None:
        return {}
    results = [_evaluate(register, claim) for claim in split_claims(answer)]
    return {result.claim.start: result for result in results if result is not None}
