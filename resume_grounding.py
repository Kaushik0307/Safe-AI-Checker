"""Check claims against the labelled sections of a single-candidate résumé."""

import re
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal

from semantic_grounding import (
    AMBIGUOUS_SCOPE, CONDITION, CONTRADICTED, INSUFFICIENT, SUPPORTED,
    Candidate, ClaimResult, Passage, Span, _combine_parts, _located_passages, _split_fact_spans,
)


RESUME_SECTION = re.compile(
    r"(?:#{1,6}\s*)?(?P<title>education|(?:technical )?skills|(?:work |professional )?experience|"
    r"employment|projects?|certifications?|training|publications?|awards|extracurriculars)\s*:?", re.I,
)
PERSON = re.compile(r"[^\W\d_]+(?:[.'’\-][^\W\d_]+)*")
AFFILIATION = re.compile(
    r"(?P<person>.+?)\s+(?:(?:is|are) from|attended|studied (?:at|in)|did (?:his|her|their) studies (?:at|in))"
    r"\s+(?P<school>.+?)\s*[.!?]?", re.I,
)
SKILL = re.compile(
    r"(?:knows?|(?:has|have) (?:skills?(?: in| like| such as)?|knowledge of)|is having knowledge of|"
    r"(?P<proficiency>is (?:well versed|proficient|experienced|an expert) in)) (?P<skills>.+)", re.I,
)
PRACTICE = re.compile(r"has (?:(?:professional|work) )?experience (?:in|with|using) (?P<topic>.+)", re.I)
ROLE = re.compile(
    r"(?:(?P<current>works?|(?:(?:is|are) )?working)|worked|(?:has|have) worked|served)"
    r" as (?:an? )?(?P<title>.+?) (?:at|in|for) (?P<company>.+)", re.I,
)
GRADUATE = re.compile(
    r"(?:is|are|was|were) (?:an? )?(?P<field>[\w][\w &()'-]*?) graduate"
    r"(?: with (?:(?P<before>CGPA|GPA)(?: of)? )?(?P<grade>\d+(?:\.\d+)?)(?: (?P<after>CGPA|GPA))?)?", re.I,
)
DEGREE_NAME = (
    r"(?:B\.?\s*(?:Tech|Eng|Sc|E|S|A)\.?|Bachelor of (?:Technology|Engineering|Science|Arts)"
    r"|Bachelor(?:[’']s degree)?)"
)
DEGREE_NAME_IN_LINE = re.compile(rf"\b{DEGREE_NAME}(?!\w)", re.I)
DEGREE = re.compile(
    rf"\b{DEGREE_NAME}\s+(?:in|of)\s+"
    r"(?P<field>[^,;]+?)(?=\s*[,;]|\s+(?:CGPA|GPA)\b|$)", re.I,
)
GRADE = re.compile(r"\b(?P<metric>CGPA|GPA)\b\s*(?::\s*|of\s+)?(?P<value>\d+(?:\.\d+)?)\b", re.I)
GRADE_CLAIMS = (
    re.compile(
        rf"(?:has|have|earned|got|scored) (?:an? )?(?P<metric>CGPA|GPA)(?: of)? "
        rf"(?P<value>\d+(?:\.\d+)?) (?:in|for) (?:an? )?(?P<degree>{DEGREE_NAME})", re.I
    ),
    re.compile(
        rf"(?:earned|got|scored) (?P<value>\d+(?:\.\d+)?) (?P<metric>CGPA|GPA) "
        rf"(?:in|for) (?:an? )?(?P<degree>{DEGREE_NAME})", re.I
    ),
    re.compile(
        rf"(?:has|have|earned|got|scored) (?:an? )?(?P<degree>{DEGREE_NAME}) "
        r"(?P<metric>CGPA|GPA)(?: of)? (?P<value>\d+(?:\.\d+)?)", re.I
    ),
)
ONGOING_STUDY = re.compile(r"\b(?:expected|anticipated|pursuing|in progress|ongoing|candidate)\b", re.I)
COMPLETED_STUDY = re.compile(r"\b(?:completed|graduated|awarded)\b", re.I)
FACET_JOIN = re.compile(
    r"\s*,?\s+and\s+(?=(?:knows?|has|have|earned|got|scored|(?:(?:is|are)\s+)?working\s+as"
    r"|(?:works?|worked|served)\s+as|(?:is|are|was|were)\s+(?:an?\s+)?[\w\s&()'-]+\s+graduate)\b)", re.I,
)
FIELD = re.compile(r"^(?:[•*-]\s*)?(?P<label>[\w &()/+\-]{1,55}):\s*(?P<content>.+)$")
WORK_ACTION = re.compile(r"\b(?:worked|built|developed|implemented|used|automated|configured|deployed|designed|led|maintained|managed|delivered|integrated)\b", re.I)
QUALIFIED = re.compile(r"\b(?:no|not|never|without|only|considered|planned|would|learning|exposure to)\b", re.I)
PRONOUN = re.compile(r"(?:he|she|they) (?=\S)", re.I)
SAME_SENTENCE = re.compile(r"\s*,?\s*(?:and|but|;)\s*", re.I)
UNIVERSITY = re.compile(r"(?P<family>.+?\buniversity)\b(?: (?P<suffix>[^,;:!?]+))?", re.I)
CAMPUS = re.compile(r"(?:[A-Z][\w'’\-]*)(?: (?:[A-Z][\w'’\-]*)){0,2}")
MONTH = r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
DATE = rf"(?:{MONTH}\.?\s+)?(?:19|20)[0-9]{{2}}"
DATE_SUFFIX = re.compile(rf"\s+{DATE}(?:\s*[-–—]\s*(?:{DATE}|present))?$", re.I)
STUDY_PERIOD = re.compile(rf"\b{DATE}\s*[-–—]\s*(?P<end>{DATE})$", re.I)


@dataclass(frozen=True)
class Section:
    heading: Span
    lines: list[Span]


def _lines(text: str):
    for match in re.finditer(r"[^\r\n]+", text):
        content = match[0].strip()
        if content:
            start = match.start() + len(match[0]) - len(match[0].lstrip())
            yield Span(content, start, start + len(content))


def _campus(university: re.Match[str]) -> str | None:
    suffix = university["suffix"]
    if suffix and CAMPUS.fullmatch(suffix) and suffix.split()[0].casefold() not in {"of", "and", "college", "school"}:
        return suffix
    return None


def _different_campuses(first: re.Match[str], second: re.Match[str]) -> bool:
    left, right = _campus(first), _campus(second)
    if left is None or right is None:
        return False
    labels = [re.sub(r" campus$", "", label, flags=re.I) for label in (left, right)]
    if labels[0].casefold() == labels[1].casefold():
        return False
    # A short abbreviation may denote the place spelled out in the other label.
    return not any(
        label.isupper() and len(label) <= 4 and label[0].casefold() == other[0].casefold()
        for label, other in (labels, labels[::-1])
    )


def _section_name(title: str) -> str:
    title = title.casefold()
    if title.endswith("skills"):
        return "skills"
    if title.endswith("experience") or title == "employment":
        return "experience"
    return title


def _sections(lines: list[Span]) -> dict[str, Section]:
    headings = [(index, _section_name(match["title"])) for index, line in enumerate(lines)
                if (match := RESUME_SECTION.fullmatch(line.text))]
    sections = {}
    for index, (start, title) in enumerate(headings):
        end = headings[index + 1][0] if index + 1 < len(headings) else len(lines)
        sections.setdefault(title, Section(lines[start], lines[start + 1:end]))
    return sections


def _blocks(reference: str, lines: list[Span], boundary):
    start = None
    for line in lines:
        if start is None or boundary(line.text):
            if start is not None:
                yield Span(reference[start:previous], start, previous)
            start = line.start
        previous = line.end
    if start is not None:
        yield Span(reference[start:previous], start, previous)


def _evidenced(claim, verdict, reason, person, section, lines, label):
    evidence = tuple(
        Candidate(Passage(f"p{line.start}", line.text, line.start, line.end,
                          section.heading.text, (person, section.heading)), rank, label)
        for rank, line in enumerate(lines, 1)
    )
    return ClaimResult(claim, verdict, reason, evidence, evidence)


def _education(claim, school, person, section):
    university = UNIVERSITY.fullmatch(school)
    if university is None:
        return None
    same_family = []
    for line in section.lines:
        name = DATE_SUFFIX.sub("", " ".join(line.text.split()))
        entry = UNIVERSITY.fullmatch(name)
        if entry and entry["family"].casefold() == university["family"].casefold():
            if name.casefold() == school.casefold():
                return _evidenced(claim, SUPPORTED, "The résumé lists this university in Education.",
                                   person, section, [line], "education evidence")
            same_family.append((entry, line))
    if len(same_family) == 1 and _different_campuses(university, same_family[0][0]):
        entry, line = same_family[0]
        return _evidenced(claim, CONTRADICTED, f"The Education entry lists {entry[0]} for this university.",
                           person, section, [line], "education evidence")
    reason = "The Education entries do not identify the claimed university or campus unambiguously."
    return ClaimResult(claim, INSUFFICIENT, reason if same_family else "No Education entry names the claimed university.")


def _ended_study_period(text: str, today: date) -> bool:
    period = STUDY_PERIOD.search(text)
    if period is None:
        return False
    end = period["end"].replace(".", "").split()
    year = int(end[-1])
    if len(end) == 1:
        return year < today.year
    month = datetime.strptime(end[0][:3], "%b").month
    return (year, month) < (today.year, today.month)


def _degree(claim, match, person, section):
    def field_name(value):
        name = value.casefold().strip().replace("&", "and")
        return {"cse": "computer science and engineering"}.get(name, name)

    field = field_name(match["field"])
    grade = Decimal(match["grade"]) if match["grade"] else None
    metrics = {value.casefold() for value in (match["before"], match["after"]) if value}
    if len(metrics) > 1:
        return ClaimResult(claim, INSUFFICIENT, "The claim names two different grading measures.")
    conflicts = []
    comparable = 0
    today = date.today()
    for index, line in enumerate(section.lines):
        entry = DEGREE.search(line.text)
        if entry is None:
            continue
        recorded_field = field_name(entry["field"])
        if field not in {recorded_field, recorded_field.partition("(")[0].rstrip()}:
            continue
        previous = section.lines[index - 1] if index else None
        period = previous if previous and _ended_study_period(previous.text, today) else None
        if ONGOING_STUDY.search(line.text) or QUALIFIED.search(line.text):
            continue
        if period is None and not COMPLETED_STUDY.search(line.text):
            continue
        comparable += 1
        lines = [period, line] if period else [line]
        scores = [Decimal(score["value"]) for score in GRADE.finditer(line.text)
                  if not metrics or score["metric"].casefold() in metrics]
        if grade is None or scores == [grade]:
            reason = ("Education lists the completed degree." if grade is None else
                      "Education lists the completed degree and the stated grade.")
            return _evidenced(claim, SUPPORTED, reason,
                               person, section, lines, "education evidence")
        if len(scores) == 1:
            conflicts.append(lines)
    if comparable == 1 and conflicts:
        return _evidenced(claim, CONTRADICTED, "Education records a different grade for the stated degree.",
                           person, section, conflicts[0], "education evidence")
    return ClaimResult(claim, INSUFFICIENT, "Education does not establish the claimed degree and grade together.")


def _degree_key(value: str) -> str:
    key = re.sub(r"[.\s]", "", value.casefold())
    return {
        "bacheloroftechnology": "btech", "bachelorofengineering": "beng", "be": "beng",
        "bachelorofscience": "bsc", "bachelorofarts": "ba",
    }.get(key, key)


def _degree_grade(claim, match, person, section):
    degree = _degree_key(match["degree"])
    metric = match["metric"].casefold()
    entries = []
    for line in section.lines:
        credentials = list(DEGREE_NAME_IN_LINE.finditer(line.text))
        if any(_degree_key(item[0]) == degree for item in credentials):
            entries.append((line, credentials))
    if len(entries) == 1:
        line, credentials = entries[0]
        if len(credentials) == 1 and not QUALIFIED.search(line.text):
            credential, = credentials
            grades = [grade for grade in GRADE.finditer(line.text, credential.end())
                      if grade["metric"].casefold() == metric]
            if len(grades) == 1:
                grade, = grades
                verdict = SUPPORTED if Decimal(grade["value"]) == Decimal(match["value"]) else CONTRADICTED
                reason = f"The Education entry records a {grade['metric'].upper()} of {grade['value']} for this degree."
                label = "education evidence" if verdict == SUPPORTED else "contradiction"
                return _evidenced(claim, verdict, reason, person, section, [line], label)
    return ClaimResult(claim, INSUFFICIENT, "Education does not identify one comparable grade for the stated degree.")


def _skill_items(text: str) -> set[str]:
    return {value.casefold() for item in re.split(r"[,;/|]|\s+and\s+", text, flags=re.I)
            if (value := item.strip().rstrip("."))}


def _skills(reference, claim, match, person, section):
    matches = {}
    required = _skill_items(re.sub(r"^(?:[-–—]\s+|:\s*)", "", match["skills"]))
    strong = match["proficiency"] is not None
    for row in _blocks(reference, section.lines, lambda text: FIELD.match(text) or text.startswith("•")):
        text = " ".join(row.text.split())
        field = FIELD.fullmatch(text)
        label = field["label"] if field else ""
        if QUALIFIED.search(text) or (strong and not re.search(r"\b(?:advanced|expert|proficient)\b", label, re.I)):
            continue
        items = _skill_items(field["content"] if field else text.lstrip("•*- "))
        for item in required.intersection(items):
            matches.setdefault(item, row)
    if required and required.issubset(matches):
        rows = sorted(set(matches.values()), key=lambda row: row.start)
        return _evidenced(claim, SUPPORTED, "The résumé lists the claimed skills.", person, section, rows, "skills evidence")
    missing = "The résumé does not establish the claimed proficiency." if strong else "The Skills section does not list all the named skills."
    return ClaimResult(claim, INSUFFICIENT, missing)


def _work_record(reference, claim, match, person, section):
    if match.re is PRACTICE:
        topic = re.compile(r"(?<![\w+#.-])" + re.escape(match["topic"]) + r"(?![\w+#-])", re.I)
        def starts_work_record(text):
            return text.startswith(("•", "- ", "* ")) or DATE_SUFFIX.search(text)

        for block in _blocks(reference, section.lines, starts_work_record):
            for sentence in _located_passages(block.text, block.start):
                text = " ".join(sentence.text.split())
                if WORK_ACTION.search(text) and topic.search(text) and not QUALIFIED.search(text):
                    return _evidenced(claim, SUPPORTED, "Work Experience documents the claimed activity.",
                                       person, section, [sentence], "work evidence")
        return ClaimResult(claim, INSUFFICIENT, "Work Experience does not establish the claimed activity.")

    def company_key(name):
        return re.sub(r"\blabs$", "lab", name.casefold())

    entries = []
    for index, organization in enumerate(section.lines[:-1]):
        title = section.lines[index + 1]
        name = DATE_SUFFIX.sub("", organization.text)
        if name == organization.text or company_key(name) != company_key(match["company"]):
            continue
        entries.append((name, organization, title))
    exact = [entry for entry in entries if entry[0].casefold() == match["company"].casefold()]
    if exact or len({name.casefold() for name, _, _ in entries}) == 1:
        for _, organization, title in exact or entries:
            if match["current"] and not organization.text.casefold().endswith("present"):
                continue
            if title.text.casefold().split(" (", 1)[0] == match["title"].casefold():
                entry = Span(reference[organization.start:title.end], organization.start, title.end)
                return _evidenced(claim, SUPPORTED, "The résumé lists the role under this employer.",
                                   person, section, [entry], "work evidence")
    return ClaimResult(claim, INSUFFICIENT, "Work Experience does not establish the claimed role at that employer.")


def _resume_facet(reference, claim, body, person, sections):
    if "skills" in sections and (match := SKILL.fullmatch(body)):
        result = _skills(reference, claim, match, person, sections["skills"])
        return result, result.verdict == SUPPORTED
    if "experience" in sections:
        if match := PRACTICE.fullmatch(body):
            return _work_record(reference, claim, match, person, sections["experience"]), match["topic"].islower()
        if match := ROLE.fullmatch(body):
            return _work_record(reference, claim, match, person, sections["experience"]), False
    if "education" in sections:
        education = sections["education"]
        if match := GRADUATE.fullmatch(body):
            return _degree(claim, match, person, education), False
        for pattern in GRADE_CLAIMS:
            if match := pattern.fullmatch(body):
                return _degree_grade(claim, match, person, education), False
    return None, False


def _resume_body(reference, claim, body, person, sections):
    # Keep negation, conditions, and quoted text scoped to the original claim.
    if not (CONDITION.search(body) or AMBIGUOUS_SCOPE.search(body) or re.search(r'["“”]', body)):
        parts = FACET_JOIN.split(body)
        joins = list(FACET_JOIN.finditer(claim.text))
        if 1 < len(parts) <= 4 and len(joins) + 1 == len(parts):
            spans = _split_fact_spans(claim, joins)
            verified = [_resume_facet(reference, span, part, person, sections)[0]
                        for span, part in zip(spans, parts, strict=True)]
            if all(verified):
                return _combine_parts(claim, verified), False
    return _resume_facet(reference, claim, body, person, sections)


def check_resume(reference: str, answer: str, claims: list[Span]) -> dict[int, ClaimResult]:
    lines = list(_lines(reference))
    if len(lines) < 3:
        return {}
    person = lines[0]
    names = person.text.casefold().split()
    if not 2 <= len(names) <= 6 or not all(PERSON.fullmatch(name) for name in names):
        return {}

    sections = _sections(lines[1:])
    if len({"education", "skills", "experience"}.intersection(sections)) < 2 and not (
        len(sections) >= 2 and "education" in sections
    ):
        return {}
    results = {}
    aliases = [" ".join(names[:count]) for count in range(len(names), 0, -1)] + ["the candidate"]
    headings = [_section_name(match["title"]) for line in lines[1:] if (match := RESUME_SECTION.fullmatch(line.text))]
    if all(headings.count(section) == 1 for section in ("education", "skills", "experience")):
        aliases.append("you")
    owner = re.compile(rf"(?:{'|'.join(map(re.escape, aliases))}) (?=\S)", re.I)
    previous = None
    inherit_owner = False
    for claim in claims:
        text = " ".join(claim.text.lstrip(". ").rstrip(".!? ").split())
        subject = owner.match(text)
        named = subject is not None
        if not named and inherit_owner and SAME_SENTENCE.fullmatch(answer[previous.end:claim.start]):
            subject = PRONOUN.match(text)
        inherit_owner, previous = False, claim
        result = None
        if (affiliation := AFFILIATION.fullmatch(text)) and "education" in sections:
            if named:
                result = _education(claim, affiliation["school"], person, sections["education"])
            elif UNIVERSITY.fullmatch(affiliation["school"]):
                result = ClaimResult(claim, INSUFFICIENT, "The résumé header does not identify the person in this claim.")
        elif subject:
            body = text[subject.end():]
            result, can_inherit = _resume_body(reference, claim, body, person, sections)
            inherit_owner = named and can_inherit
        if result:
            results[claim.start] = result
    return results
