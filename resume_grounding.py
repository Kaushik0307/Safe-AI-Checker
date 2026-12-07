"""Resolve university affiliations from a résumé's education entries."""

import re

from semantic_grounding import CONTRADICTED, INSUFFICIENT, SUPPORTED, Candidate, ClaimResult, Passage, Span


EDUCATION = re.compile(r"(?:#\s*)?education\s*:?", re.I)
RESUME_SECTION = re.compile(
    r"(?:#\s*)?(?:technical skills|skills|(?:work |professional )?experience|employment|"
    r"projects?|certifications?|training|publications?|awards|extracurriculars)\s*:?", re.I,
)
PERSON = re.compile(r"[^\W\d_]+(?:[.'’\-][^\W\d_]+)*")
AFFILIATION = re.compile(r"(?P<person>.+?)\s+(?:is from|attended|studied at)\s+(?P<school>.+?)\s*[.!?]?", re.I)
UNIVERSITY = re.compile(r"(?P<family>.+?\buniversity)\b(?: (?P<suffix>[^,;:!?]+))?", re.I)
CAMPUS = re.compile(r"(?:[A-Z][\w'’\-]*)(?: (?:[A-Z][\w'’\-]*)){0,2}")
MONTH = r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
DATE = rf"(?:{MONTH}\.?\s+)?(?:19|20)[0-9]{{2}}"
DATE_SUFFIX = re.compile(rf"\s+{DATE}(?:\s*[-–—]\s*(?:{DATE}|present))?$", re.I)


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


def check_resume_education(reference: str, claims: list[Span]) -> dict[int, ClaimResult]:
    lines = list(_lines(reference))
    if len(lines) < 3:
        return {}
    person = lines[0]
    names = person.text.casefold().split()
    if not 2 <= len(names) <= 6 or not all(PERSON.fullmatch(name) for name in names):
        return {}

    heading = next((index for index, line in enumerate(lines) if EDUCATION.fullmatch(line.text)), None)
    if heading is None or not any(RESUME_SECTION.fullmatch(line.text) for line in lines[1:]):
        return {}
    education = lines[heading]
    entries = []
    for line in lines[heading + 1:]:
        if RESUME_SECTION.fullmatch(line.text):
            break
        school = DATE_SUFFIX.sub("", " ".join(line.text.split()))
        if university := UNIVERSITY.fullmatch(school):
            entries.append((school, university, line))
    if not entries:
        return {}

    results = {}
    for claim in claims:
        affiliation = AFFILIATION.fullmatch(" ".join(claim.text.split()))
        if affiliation is None or (university := UNIVERSITY.fullmatch(affiliation["school"])) is None:
            continue
        claimant = affiliation["person"].casefold().split()
        if claimant != ["the", "candidate"] and (len(claimant) < 2 or claimant != names[:len(claimant)]):
            results[claim.start] = ClaimResult(claim, INSUFFICIENT, "The résumé header does not identify the person in this claim.")
            continue

        school = affiliation["school"].casefold()
        same_family = [entry for entry in entries if entry[1]["family"].casefold() == university["family"].casefold()]
        match = next((entry for entry in same_family if entry[0].casefold() == school), None)
        if match:
            verdict, reason = SUPPORTED, "The résumé lists this university in Education."
        elif len(same_family) == 1 and _different_campuses(university, same_family[0][1]):
            match = same_family[0]
            verdict, reason = CONTRADICTED, f"The Education entry lists {match[0]} for this university."
        elif same_family:
            verdict, reason = INSUFFICIENT, "The Education entries do not identify the claimed university or campus unambiguously."
        else:
            verdict, reason = INSUFFICIENT, "No Education entry names the claimed university."

        evidence = ()
        if match:
            line = match[2]
            passage = Passage(f"p{line.start}", line.text, line.start, line.end, "Education", (person, education))
            evidence = (Candidate(passage, 1, "education evidence"),)
        results[claim.start] = ClaimResult(claim, verdict, reason, evidence, evidence)
    return results
