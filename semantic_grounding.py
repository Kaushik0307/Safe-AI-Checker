"""Retrieve policy passages and classify claims with conservative evidence rules."""

import math
import re
from collections import Counter
from dataclasses import dataclass, replace
from decimal import Decimal
from typing import Literal

import grounded
from model_runtime import CpuModels


Verdict = Literal["Supported", "Contradicted", "Insufficient evidence"]
SUPPORTED: Verdict = "Supported"
CONTRADICTED: Verdict = "Contradicted"
INSUFFICIENT: Verdict = "Insufficient evidence"
VERDICTS = (SUPPORTED, CONTRADICTED, INSUFFICIENT)
THRESHOLDS = {"entailment": 0.88, "contradiction": 0.88}
ENTAILMENT_EXPLANATION = "The retrieved policy passage entails the claim."
TOP_K = 5
MAX_PASSAGES = 150
MAX_EXTENDED_PASSAGES = 1_500
MAX_CLAIMS = 24

HEADING = re.compile(r"^[ \t]*(#{1,6})[ \t]+([^\n]+)$", re.MULTILINE)
LIST_LINE = re.compile(r"(?m)^[ \t]*(?:[-*+•]|\d+[.)])[ \t]+")
ORDERED_LINE = re.compile(r"(?m)^[ \t]*(?P<number>[1-9][0-9]{0,2})(?:[.)](?:[ \t]+|(?=[A-Z]))|\.\.(?=[A-Z][a-z]))")
SOURCE_FIELD = re.compile(r"(?m)^[ \t]*(?:[•*-][ \t]*)?[A-Za-z][A-Za-z /&()_-]{0,40}:[ \t]+(?=\S)")
TABLE_ROW = re.compile(r"(?m)^[^\r\n]*[ \t]\|(?:[ \t][^\r\n]*|(?=\r?$))|^[ \t]*\|[^\r\n]+\|[ \t]*(?=\r?$)")
HEADER_FIELD = re.compile(r"\b(?:id|name|description|item|product|status|price|quantity|location|type|date|time|severity|amount|total|unit)\b", re.I)
ROW_IDENTITY = re.compile(r"\b(?:id|identifier|name|device|product|item|sku|title|code)\b", re.I)
ROW_QUALIFIER = re.compile(r"\b(?:condition|eligibility|exception|restriction|scope)\b", re.I)
SCALAR = re.compile(r"(?P<value>-?\d+(?:\.\d+)?)\s*(?P<unit>[A-Za-z%µμ°]+)?")
MEASUREMENT = re.compile(
    r"(?P<scope>(?:.+?\s+)?(?:weighs?|measures?|costs?|"
    r"(?:weight|height|width|length|depth|capacity|price|count|total)\s+(?:is|was)))\s+"
    + SCALAR.pattern, re.I,
)
NON_EXACT_MEASUREMENT = re.compile(
    r"\b(?:approx(?:imately)?|around|about|roughly|typically|usually|estimated|may|can|could|might|must|"
    r"should|would|will|up to|at least|at most|between)\b", re.I,
)
PRIORITY_CODE = re.compile(r"P\d+", re.I)
TABLE_RULE = re.compile(r"[\s:|-]+")
EXCEPTION = re.compile(
    r"^(?:except\b|exceptions?:|unless\b|however\b|this (?:rule|limit|policy) does not apply\b)",
    re.I,
)
CONDITION = re.compile(r"\b(?:if|unless|except|when(?:ever)?|only|provided|until|where)\b", re.I)
CONTINUATION = re.compile(r"^(?:it|they|this (?:device|service|process|rule|item|product|feature|period))\s+", re.I)
SHARED_PREDICATE = (
    r"(?:is|are|was|were|has|have|had|requires?|uses?|includes?|contains?|supports?|records?|"
    r"closes?|opens?|accepts?|generates?|exports?|scans?|reads?|stores?|holds?|weighs?|measures?|costs?|tracks?|"
    r"charges?|pays?|sends?|issues?|refunds?|offers?|handles?|lists?|marks?|permits?)"
)
SHARED_MODAL = r"(?:can|may|must|should|will)"
MODAL_BASE_FORM = re.compile(
    r"^(?:be|have|require|use|include|contain|support|record|close|open|accept|generate|export|scan|read|"
    r"store|hold|weigh|measure|cost|track|charge|pay|send|issue|refund|offer|handle|list|mark|permit)\s", re.I,
)
SHARED_SUBJECT = re.compile(
    rf"^(?P<subject>[\w'-]+(?:\s+[\w'-]+){{0,4}}?)\s+"
    rf"(?:(?P<modal>{SHARED_MODAL})\s+)?(?=(?:be|{SHARED_PREDICATE})\s)", re.I,
)
SHARED_JOIN = re.compile(rf"(?:(?P<and_join>\s*,?\s+and\s+)|\s*,\s+)(?=(?:be|{SHARED_PREDICATE})\s+\S)", re.I)
AMBIGUOUS_SCOPE = re.compile(r"\b(?:not|never|no|or|neither|either|both|respectively)\b", re.I)
FINITE_VERB = (
    rf"\b(?:{SHARED_PREDICATE}|{SHARED_MODAL}|shall|does|do|did|happened|"
    r"remains?|remained|works?|worked|uses?|used|builds?|built|leads?|led)\b"
)
CLAUSE_BREAK = re.compile(
    r"(?:\s*,?\s+(?:and|but)\s+|\s*[,;]\s+|\s+[-–—]\s+)"
    r"(?!(?:and|but|or)\b)(?=(?:[\w'-]+\s+){1,7}" + FINITE_VERB + r")",
    re.I,
)
QUANTITY = re.compile(
    r"(?<!\w)(?P<value>-?\d+(?:[.,]\d+)*)"
    r"(?:\s*(?P<unit>%|[a-zA-Zµμ°]+\b))?"
)
DEADLINE = re.compile(r"\bwithin\s+(\d+(?:\.\d+)?)\s+(days?|hours?|weeks?)\b")
SIZE_FACT = re.compile(
    r"(?:the )?(maximum [\w ]+ size) is (\d+(?:\.\d+)?) (Mb|MB|Gb|GB)"
)
SIZE_IN_BITS = {"Mb": 10**6, "MB": 8 * 10**6, "Gb": 10**9, "GB": 8 * 10**9}
PAYMENT = re.compile(r"(.+?)\s+pays?\s+(.+?)(?:\s+for\s+(.+))?")
SHIPPING = re.compile(r"\b(?:ship(?:s|ped|ping)?|postage|deliver(?:y|ies)|freight|mailing|sending back)\b", re.I)
COST = re.compile(r"\b(?:free|fees?|costs?|charg(?:e|es|ed)|pay(?:s|ing)?|paid|covers?|covered)\b", re.I)
STOPWORDS = frozenset("a an and are as at be by can for in is it may of on or the to was will with you your".split())
EXCEPTION_CUES = frozenset("apply does except exception exceptions however never no not policy rule limit this unless".split())


@dataclass(frozen=True)
class Span:
    text: str
    start: int
    end: int


@dataclass(frozen=True)
class Passage:
    id: str
    text: str
    start: int
    end: int
    section: str | None = None
    context: tuple[Span, ...] = ()

    @property
    def table(self) -> tuple[tuple[str, str], ...]:
        spreadsheet = (self.section or "").startswith("Worksheet ")
        if self.context and (headers := _table_header(self.context[-1].text, spreadsheet=spreadsheet)):
            cells = _table_cells(self.text, spreadsheet=spreadsheet)
            if len(headers) == len(cells):
                return tuple((header, cell) for header, cell in zip(headers, cells, strict=True) if header)
        return ()

    @property
    def premise(self) -> str:
        if record := self.table:
            fields = "\n".join(f"{label}: {value}" for label, value in record if value)
            return "\n".join([*(span.text for span in self.context[:-1]), fields])
        return "\n".join([*(span.text for span in self.context), self.text])


@dataclass(frozen=True)
class Candidate:
    passage: Passage
    rank: int
    assessment: str


@dataclass(frozen=True)
class ClaimResult:
    claim: Span
    verdict: Verdict
    explanation: str
    evidence: tuple[Candidate, ...] = ()
    candidates: tuple[Candidate, ...] = ()


@dataclass(frozen=True)
class CompoundResult(ClaimResult):
    parts: tuple[ClaimResult, ...] = ()


class TextLimitError(ValueError):
    """The text cannot be processed within the request's claim or passage limits."""


def _located_passages(text: str, offset: int = 0):
    cursor = 0
    for passage in grounded._split_passages(text):
        start = text.index(passage, cursor)
        cursor = start + len(passage)
        yield Span(passage, offset + start, offset + cursor)


def _source_passages(text: str, offset: int = 0):
    cursor = 0

    def fields(start, end):
        next_start = start
        for field in SOURCE_FIELD.finditer(text, start, end):
            yield from _located_passages(text[next_start:field.start()], offset + next_start)
            next_start = field.start()
        yield from _located_passages(text[next_start:end], offset + next_start)

    for row in TABLE_ROW.finditer(text):
        yield from fields(cursor, row.start())
        leading = len(row[0]) - len(row[0].lstrip())
        body = row[0].strip()
        start = offset + row.start() + leading
        yield Span(body, start, start + len(body))
        cursor = row.end()
    yield from fields(cursor, len(text))


def _table_cells(text: str, *, spreadsheet: bool = False) -> list[str]:
    # Worksheet rows can have real blank cells at either edge.
    if not spreadsheet and text.startswith("|") and text.endswith("|"):
        text = text[1:-1]
    return [cell.strip() for cell in text.split("|")]


def _table_header(text: str, *, spreadsheet: bool = False) -> list[str]:
    cells = _table_cells(text, spreadsheet=spreadsheet)
    labels = [cell for cell in cells if cell] if spreadsheet else cells
    if (len(labels) < 2 or len(labels) != len({label.casefold() for label in labels})
            or not all(label and len(label) <= 80 and label[0].isalpha() for label in labels)
            or not any(HEADER_FIELD.search(label) for label in labels)):
        return []
    return cells


def _sections(reference: str):
    cursor = 0
    headings: list[tuple[int, Span]] = []
    for heading in HEADING.finditer(reference):
        yield cursor, heading.start(), tuple(span for _, span in headings)
        depth = len(heading[1])
        while headings and headings[-1][0] >= depth:
            headings.pop()
        title = heading[2].rstrip()
        headings.append((depth, Span(title, heading.start(2), heading.start(2) + len(title))))
        cursor = heading.end()
    yield cursor, len(reference), tuple(span for _, span in headings)


def split_reference(reference: str) -> list[Passage]:
    passages = []
    for start, end, headings in _sections(reference):
        section = " / ".join(heading.text for heading in headings) or None
        spreadsheet = (section or "").startswith("Worksheet ")
        spans = list(_source_passages(reference[start:end], start))
        lead = None
        table_header = None
        width = 0
        previous_end = start
        for index, span in enumerate(spans):
            cells = _table_cells(span.text, spreadsheet=spreadsheet) if "|" in span.text else []
            if table_header is not None and cells and TABLE_RULE.fullmatch(span.text):
                continue
            if table_header is not None and len(cells) == width:
                passages.append(Passage(f"p{span.start}", span.text, span.start, span.end, section, (*headings, table_header)))
                previous_end = span.end
                continue
            table_header = None
            headers = _table_header(span.text, spreadsheet=spreadsheet) if cells else []
            next_row = spans[index + 1].text if index + 1 < len(spans) else ""
            if headers and len(_table_cells(next_row, spreadsheet=spreadsheet)) == len(headers):
                table_header, width = span, len(headers)
                previous_end = span.end
                continue
            listed = bool(LIST_LINE.match(span.text))
            if not listed and "\n\n" in reference[previous_end:span.start].replace("\r\n", "\n"):
                lead = None
            if span.text.endswith(":") and index + 1 < len(spans) and LIST_LINE.match(spans[index + 1].text):
                lead = span
                previous_end = span.end
                continue
            context = headings + ((lead,) if listed and lead is not None else ())
            body = grounded.LIST_MARKER.sub("", span.text, count=1)
            if not listed and CONTINUATION.match(body) and index > 0:
                antecedent = spans[index - 1]
                gap = reference[antecedent.end:span.start].replace("\r\n", "\n")
                if (not gap.strip() and not re.search(r"\n[ \t]*\n", gap) and len(antecedent.text) <= 300
                        and not LIST_LINE.match(antecedent.text) and not CONTINUATION.match(antecedent.text)
                        and not EXCEPTION.match(antecedent.text) and not antecedent.text.endswith(":")):
                    context = (*context, antecedent)
            if EXCEPTION.match(body) and passages and passages[-1].section == section:
                previous = passages[-1]
                gap = reference[previous.end:span.start].replace("\r\n", "\n")
                if "\n\n" not in gap or body.lower().startswith("this "):
                    passages[-1] = Passage(
                        previous.id, reference[previous.start:span.end],
                        previous.start, span.end, section, previous.context,
                    )
                    previous_end = span.end
                    continue
            passages.append(Passage(f"p{span.start}", span.text, span.start, span.end, section, context))
            previous_end = span.end
            if not listed:
                lead = None
    return passages


def _answer_passages(answer: str):
    markers = list(ORDERED_LINE.finditer(answer))
    if len(markers) < 2 or any(int(marker["number"]) != index for index, marker in enumerate(markers, 1)):
        yield from _located_passages(answer)
        return

    # A complete ordered list can omit spaces or periods at the ends of items.
    yield from _located_passages(answer[:markers[0].start()])
    ends = [marker.start() for marker in markers[1:]] + [len(answer)]
    for marker, end in zip(markers, ends, strict=True):
        yield from _located_passages(answer[marker.end():end], marker.end())


def split_claims(answer: str) -> list[Span]:
    claims = []
    for span in _answer_passages(answer):
        marker = grounded.LIST_MARKER.match(span.text)
        cursor = marker.end() if marker else 0
        if cursor == len(span.text):
            continue
        # Conditions and quotations can govern multiple clauses.
        if not CONDITION.search(span.text) and not re.search(r'["“”]', span.text):
            for boundary in CLAUSE_BREAK.finditer(span.text, cursor):
                left = span.text[cursor:boundary.start()].rstrip()
                if re.search(FINITE_VERB, left, re.I) and not re.match(FINITE_VERB, span.text[boundary.end():], re.I):
                    claims.append(Span(left, span.start + cursor, span.start + cursor + len(left)))
                    cursor = boundary.end()
        claims.append(Span(span.text[cursor:], span.start + cursor, span.end))
    return claims


def _split_fact_spans(claim: Span, joins: list[re.Match[str]]) -> tuple[Span, ...]:
    starts = [0, *(join.end() for join in joins)]
    ends = [*(join.start() for join in joins), len(claim.text)]
    spans = []
    for start, end in zip(starts, ends, strict=True):
        raw = claim.text[start:end]
        display = raw.strip()
        offset = claim.start + start + len(raw) - len(raw.lstrip())
        spans.append(Span(display, offset, offset + len(display)))
    return tuple(spans)


def _compound_parts(claim: Span, query: Span) -> tuple[tuple[Span, Span], ...] | None:
    text = claim.text
    if CONDITION.search(text) or AMBIGUOUS_SCOPE.search(text) or re.search(r'["“”]', text):
        return None
    subject = SHARED_SUBJECT.match(text)
    resolved = SHARED_SUBJECT.match(query.text)
    if subject is None or resolved is None:
        return None
    joins = list(SHARED_JOIN.finditer(text, subject.end()))
    if not 1 <= len(joins) <= 2 or not joins[-1]["and_join"]:
        return None
    # Reuse the subject only for recognized predicates in a complete conjunction.
    spans = _split_fact_spans(claim, joins)
    predicates = [spans[0].text[subject.end():], *(span.text for span in spans[1:])]
    if any(len(predicate.split()) < 2 for predicate in predicates):
        return None  # A later object may belong to several coordinated verbs.
    modal = resolved["modal"]
    if modal and not all(MODAL_BASE_FORM.match(predicate) for predicate in predicates):
        return None
    shared_subject = " ".join(resolved["subject"].split())
    if modal:
        shared_subject += " " + modal
    parts = []
    for index, (span, predicate) in enumerate(zip(spans, predicates, strict=True)):
        hypothesis = shared_subject + " " + " ".join(predicate.split())
        if index < len(joins):
            hypothesis += "."
        parts.append((span, replace(span, text=hypothesis)))
    return tuple(parts)


def _with_answer_context(claim: Span, previous: Span | None, answer: str) -> Span:
    if previous is None or re.search(r"\n[ \t\r]*\n", answer[previous.end:claim.start]):
        return claim
    continuation = re.match(r"it\s+", claim.text, re.I)
    subject = SHARED_SUBJECT.match(previous.text)
    if continuation and subject and not CONDITION.search(previous.text):
        predicate = previous.text[subject.end():]
        if not re.search(r"\b(?:a|an|the|another)\b|\b[A-Z]\w+", predicate):
            return replace(claim, text=subject["subject"] + " " + claim.text[continuation.end():])
    return claim


def _combine_parts(claim: Span, parts: list[ClaimResult]) -> CompoundResult:
    evidence = {}
    candidates = {}
    for part in parts:
        for entry in part.evidence:
            evidence.setdefault((entry.passage.id, entry.assessment), entry)
        for entry in part.candidates:
            candidates.setdefault((entry.passage.id, entry.assessment), entry)
    if any(part.verdict == CONTRADICTED for part in parts):
        verdict, reason = CONTRADICTED, "The cited evidence contradicts at least one part of this claim."
    elif all(part.verdict == SUPPORTED for part in parts):
        verdict, reason = SUPPORTED, "The cited evidence supports each part of this claim."
    elif any(part.verdict == SUPPORTED for part in parts):
        verdict, reason = INSUFFICIENT, "The source establishes only part of this claim."
    else:
        verdict, reason = INSUFFICIENT, "The source does not establish each part of this claim."
    return CompoundResult(claim, verdict, reason, tuple(evidence.values()), tuple(candidates.values()), tuple(parts))


def _terms(text: str) -> list[str]:
    return [
        term for term in re.findall(r"\w+(?:\.\d+)?", text.lower())
        if term not in STOPWORDS
    ]


class BM25:
    def __init__(self, passages: list[str]):
        self.documents = [Counter(_terms(passage)) for passage in passages]
        self.lengths = [sum(document.values()) for document in self.documents]
        self.average = max(1, sum(self.lengths) / len(self.lengths))
        frequencies = Counter(term for document in self.documents for term in document)
        self.idf = {
            term: math.log1p((len(passages) - count + 0.5) / (count + 0.5))
            for term, count in frequencies.items()
        }

    def score(self, claim: str) -> list[float]:
        query = set(_terms(claim))
        scores = []
        for document, length in zip(self.documents, self.lengths, strict=True):
            normalizer = 1.5 * (0.25 + 0.75 * length / self.average)
            scores.append(sum(
                self.idf[term] * (count * 2.5) / (count + normalizer)
                for term in query if (count := document[term])
            ))
        return scores


def _fuse(lexical: list[float], dense: list[float]) -> list[int]:
    scores: Counter[int] = Counter()
    for ranking in (lexical, dense):
        order = sorted(range(len(ranking)), key=lambda index: (-ranking[index], index))
        for rank, index in enumerate(order[:TOP_K * 2], 1):
            if ranking[index] > 0:
                scores[index] += 1 / (60 + rank)
    return sorted(scores, key=lambda index: (-scores[index], index))[:TOP_K]


def _quantities(text: str) -> tuple[tuple[str, str], ...]:
    result = []
    for line in text.splitlines():
        content = grounded.LIST_MARKER.sub("", line.lstrip(), count=1)
        for match in QUANTITY.finditer(content):
            unit = match["unit"] or ""
            if re.fullmatch(r"days?|hours?|weeks?|months?|years?|minutes?|seconds?", unit, re.I):
                unit = unit.lower().rstrip("s")
            result.append((match["value"], unit))
    return tuple(result)


def _prose(text: str) -> str:
    return " ".join(grounded.LIST_MARKER.sub("", text, count=1).lower().split()).rstrip(".")


def _extends_deadline(passage: Passage, claim: str) -> bool:
    if len(_quantities(passage.text)) != 1 or len(_quantities(claim)) != 1:
        return False
    premise, hypothesis = _prose(passage.text), _prose(claim)
    if passage.context:
        return False
    if any(re.search(r"\b(?:not|never|unless|except)\b", text) for text in (premise, hypothesis)):
        return False
    if not all(re.search(r"\b(?:may|can)\b", text) for text in (premise, hypothesis)):
        return False
    policy_limit, claim_limit = DEADLINE.search(premise), DEADLINE.search(hypothesis)
    if policy_limit is None or claim_limit is None:
        return False

    def scope(text: str) -> str:
        text = re.sub(r"^(?:customers|you) (?:may|can) ", "customer may ", text)
        return DEADLINE.sub(lambda match: "within <limit> " + match[2].rstrip("s"), text)

    return scope(premise) == scope(hypothesis) and Decimal(claim_limit[1]) > Decimal(policy_limit[1])


def _changes_maximum_size(passage: Passage, claim: str) -> bool:
    if passage.context:
        return False

    def parse(text: str):
        content = grounded.LIST_MARKER.sub("", text, count=1)
        words = " ".join(content.split()).rstrip(".").split(" ")
        return SIZE_FACT.fullmatch(" ".join(word.lower() for word in words[:-1]) + " " + words[-1])

    source, answer = parse(passage.text), parse(claim)
    if source is None or answer is None or source[1] != answer[1]:
        return False
    return Decimal(source[2]) * SIZE_IN_BITS[source[3]] != Decimal(answer[2]) * SIZE_IN_BITS[answer[3]]


def _roles_reversed(premise: str, claim: str) -> bool:
    source = PAYMENT.fullmatch(_prose(premise))
    answer = PAYMENT.fullmatch(_prose(claim))
    if source is None or answer is None:
        return False

    def party(text: str) -> str:
        return text.removeprefix("the ")

    return (
        party(source[1]) != party(source[2])
        and party(source[1]) == party(answer[2])
        and party(source[2]) == party(answer[1])
        and source[3] == answer[3]
    )


def _omits_exception(passage: Passage, claim: str) -> bool:
    spans = tuple(_source_passages(passage.text))
    if len(spans) < 2:
        return False
    base_terms = set(_terms(spans[0].text))
    claim_terms = set(_terms(claim))
    for span in spans[1:]:
        if EXCEPTION.match(_prose(span.text)):
            scope = set(_terms(span.text)) - base_terms - EXCEPTION_CUES
            if not scope or not scope.issubset(claim_terms):
                return True
    return False


def _record_key(record: tuple[tuple[str, str], ...], claim: str) -> str | None:
    names = [value for label, value in record if value and ROW_IDENTITY.search(label)] or [record[0][1]]
    return next((name for name in names if name and re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", claim, re.I)), None)


def _record_value(record: tuple[tuple[str, str], ...], claim: str, key: str) -> tuple[str, str] | None:
    if any(value and (ROW_QUALIFIER.search(label) or CONDITION.search(value)) for label, value in record):
        return None
    for label, value in record:
        if not value:
            continue
        field, entity = re.escape(label), re.escape(key)
        stated = re.fullmatch(rf"(?:(?:the )?{field} (?:for|of) {entity}|{entity}['’]s {field}) is (.+?)\s*[.!?]?", claim, re.I)
        if stated is None:
            continue
        document_number, claim_number = SCALAR.fullmatch(value), SCALAR.fullmatch(stated[1])
        if document_number and claim_number and document_number["unit"] == claim_number["unit"]:
            if Decimal(document_number["value"]) == Decimal(claim_number["value"]):
                return "entailment", f"The row records {value} in the {label} column."
            return "contradiction", f"The row records {value} in the {label} column."
        if value == stated[1] or (not re.search(r"\d", value) and value.casefold() == stated[1].casefold()):
            return "entailment", f"The row records {value} in the {label} column."
        if label.casefold() in {"priority", "severity"} and all(PRIORITY_CODE.fullmatch(code) for code in (value, stated[1])):
            verdict = "entailment" if value.casefold() == stated[1].casefold() else "contradiction"
            return verdict, f"The row records {value} in the {label} column."
    return None


def _exact_measurement(text: str) -> re.Match[str] | None:
    if CONDITION.search(text) or AMBIGUOUS_SCOPE.search(text) or NON_EXACT_MEASUREMENT.search(text):
        return None
    return MEASUREMENT.fullmatch(" ".join(text.rstrip(".").split()))


def _direct_fact(passage: Passage, claim: str) -> tuple[str, str] | None:
    if passage.context or claim.endswith("?"):
        return None
    requested = _exact_measurement(claim)
    source = Span(passage.text, passage.start, passage.end)
    parts = _compound_parts(source, source) or ()
    if (not requested and not parts) or _omits_exception(passage, claim):
        return None
    compare = [passage.text, *(query.text for _, query in parts)]
    labels = set()
    for text in compare:
        if parts and grounded._normalize(text) == grounded._normalize(claim):
            labels.add("entailment")
        stated = _exact_measurement(text) if requested else None
        if (requested and stated and stated["scope"].casefold() == requested["scope"].casefold()
                and stated["unit"] == requested["unit"]):
            agrees = Decimal(stated["value"]) == Decimal(requested["value"])
            labels.add("entailment" if agrees else "contradiction")
    if labels == {"entailment"}:
        return "entailment", ENTAILMENT_EXPLANATION
    if labels == {"contradiction"}:
        return "contradiction", "The source gives a different value for the same measurement."
    if labels:
        return "unresolved", "The passage reports different values for the same measurement."
    return None


def _assess_rules(passage: Passage, premise: str, claim: str, claim_quantities, cosine: float, lexical: float) -> tuple[str, str] | None:
    record = passage.table
    key = None
    if record:
        key = _record_key(record, claim)
        if key is None:
            return "unrelated", "The row describes a different or unspecified record."
        if comparison := _record_value(record, claim, key):
            return comparison
    if _extends_deadline(passage, claim):
        return "contradiction", "The claim extends the policy deadline under the same stated conditions."
    if _changes_maximum_size(passage, claim):
        return "contradiction", "The claim changes the stated maximum size after converting both quantities to bits."
    if cosine < 0.32 and lexical == 0:
        return "unrelated", "The passage has weak retrieval relevance."
    if CONTINUATION.match(passage.text) and not passage.context:
        return "unresolved", "The passage refers back to a subject that could not be identified."
    if SHIPPING.search(claim) and COST.search(claim):
        if not SHIPPING.search(premise) or not COST.search(premise):
            return "unrelated", "The passage does not discuss shipping costs."
    if _roles_reversed(passage.text, claim):
        return "unresolved", "The claim switches payer and payee."
    if decision := _direct_fact(passage, claim):
        return decision
    if _quantities(premise) != claim_quantities:
        if not claim_quantities:
            return "unresolved", "The retrieved passage does not establish this claim on its own."
        return "unresolved", "Quantities differ or are missing, and equivalent scope could not be verified."
    if premise == claim and not claim.endswith("?") and not _omits_exception(passage, claim):
        return "entailment", ENTAILMENT_EXPLANATION
    return None


def _assess_inference(passage: Passage, premise: str, claim: str, scores) -> tuple[str, str]:
    if scores is None:
        return "unresolved", "The pair exceeds the inference token limit."
    label = max(scores, key=scores.get)
    if label == "contradiction" and scores[label] >= THRESHOLDS[label]:
        key = _record_key(record, claim) if (record := passage.table) else None
        terms = set(_terms(claim))
        overlap = terms.intersection(_terms(premise))
        if (key and not overlap.difference(_terms(key))) or 2 * len(overlap) < len(terms):
            return "unresolved", "The passage addresses only part of this claim."
    if label == "entailment":
        if _omits_exception(passage, claim):
            return "unresolved", "The claim omits a nearby policy exception."
        # Specific policy qualifiers require explicit coverage.
        qualifiers = set(re.findall(
            r"\b(?:unopened|unused|sealed|eligible|only|unless|except|if|provided)\b",
            premise.lower(),
        ))
        if qualifiers.difference(re.findall(r"\w+", claim.lower())):
            return "unresolved", "The claim omits a policy qualifier."
    if label in THRESHOLDS and scores[label] >= THRESHOLDS[label]:
        reason = {
            "entailment": ENTAILMENT_EXPLANATION,
            "contradiction": "The retrieved policy passage contradicts the claim.",
        }
        return label, reason[label]
    return "unresolved", "The model found no strong entailment or contradiction."


class SemanticEngine:
    def __init__(self, models: CpuModels):
        self.models = models

    def check(self, reference: str, answer: str, *, extended: bool = False) -> list[ClaimResult]:
        passages, claims = split_reference(reference), split_claims(answer)
        _check_limits(passages, claims, extended)
        if not claims:
            return []
        if not passages:
            return [ClaimResult(claim, INSUFFICIENT, "The reference contains no policy passages.") for claim in claims]

        premises = [passage.premise for passage in passages]
        bm25 = BM25(premises)
        plan = []
        previous = None
        for claim in claims:
            query = _with_answer_context(claim, previous, answer)
            previous = claim
            plan.append(_compound_parts(claim, query) or ((claim, query),))
        queries = [query for parts in plan for _, query in parts]
        _check_limits(passages, queries, extended)
        lexical = [bm25.score(query.text) for query in queries]
        dense = self.models.similarities(premises, [query.text for query in queries])
        scored = iter(self._score(passages, premises, queries, dense, lexical))
        results = []
        for claim, parts in zip(claims, plan, strict=True):
            if len(parts) > 1:
                results.append(_combine_parts(claim, [replace(next(scored), claim=span) for span, _ in parts]))
            else:
                results.append(replace(next(scored), claim=claim))
        return results

    def _score(self, passages, premises, claims, dense, lexical_scores) -> list[ClaimResult]:
        rankings = []
        pending = {}
        for claim, similarities, lexical in zip(claims, dense, lexical_scores, strict=True):
            claim_quantities = _quantities(claim.text)
            ranking = []
            for index in _fuse(lexical, similarities):
                pair = (premises[index], claim.text)
                decision = _assess_rules(
                    passages[index], *pair, claim_quantities, similarities[index], lexical[index],
                )
                ranking.append((index, decision))
                if decision is None:
                    pending[pair] = None
            rankings.append(ranking)

        scores = dict(zip(pending, self.models.infer(list(pending)), strict=True)) if pending else {}
        results = []
        for claim, ranking in zip(claims, rankings, strict=True):
            candidates = []
            entailments = []
            contradictions = []
            reasons = []
            for rank, (index, decision) in enumerate(ranking, 1):
                passage = passages[index]
                pair = (premises[index], claim.text)
                label, reason = decision or _assess_inference(passage, *pair, scores[pair])
                candidate = Candidate(passage, rank, label)
                candidates.append(candidate)
                if label == "entailment":
                    entailments.append((candidate, reason))
                elif label == "contradiction":
                    contradictions.append((candidate, reason))
                if label != "unrelated":
                    reasons.append(reason)
            if entailments and contradictions:
                evidence = (entailments[0][0], contradictions[0][0])
                results.append(ClaimResult(claim, INSUFFICIENT, "Credible policy passages disagree.", evidence, tuple(candidates)))
            elif entailments or contradictions:
                match, explanation = (entailments or contradictions)[0]
                verdict = SUPPORTED if entailments else CONTRADICTED
                results.append(ClaimResult(claim, verdict, explanation, (match,), tuple(candidates)))
            else:
                reason = reasons[0] if reasons else "No sufficiently relevant policy passage was retrieved."
                results.append(ClaimResult(claim, INSUFFICIENT, reason, candidates=tuple(candidates)))
        return results


def _check_limits(passages, claims, extended=False):
    limit = MAX_EXTENDED_PASSAGES if extended else MAX_PASSAGES
    if len(passages) > limit or len(claims) > MAX_CLAIMS:
        raise TextLimitError(f"Use at most {limit:,} reference passages and {MAX_CLAIMS} answer claims.")


def check_baseline(reference: str, answer: str, *, extended: bool = False) -> list[ClaimResult]:
    passages = list(_located_passages(reference))
    claims = list(_located_passages(answer))
    _check_limits(passages, claims, extended)
    originals = {}
    for span in passages:
        originals.setdefault(span.text, span)
    results = []
    for claim, result in zip(claims, grounded.check_grounding(reference, answer), strict=True):
        if result.evidence is None:
            results.append(ClaimResult(claim, INSUFFICIENT, "No exact match in deterministic mode."))
        else:
            span = originals[result.evidence]
            passage = Passage(f"p{span.start}", span.text, span.start, span.end)
            evidence = Candidate(passage, 1, "exact match")
            results.append(ClaimResult(claim, SUPPORTED, "The normalized passages match.", (evidence,), (evidence,)))
    return results
