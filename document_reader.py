"""Extract reviewable text from local reference documents."""

import io
import json
import posixpath
import re
import sys
from contextlib import closing, redirect_stdout
from dataclasses import asdict, dataclass
from functools import lru_cache
from html.parser import HTMLParser
from zipfile import ZipFile


TEXT = {".txt", ".md", ".csv", ".tsv"}
HTML = {".htm", ".html"}
IMAGES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
OFFICE = {".docx", ".pptx", ".xlsx"}
FORMATS = TEXT | HTML | IMAGES | OFFICE | {".pdf"}
MAX_UPLOAD_BYTES = 12 * 1024 * 1024
MAX_EXTRACTED_CHARS = 80_000
MAX_OCR_PAGES = 12
MAX_PAGES = 60
MAX_ARCHIVE_BYTES = 48 * 1024 * 1024
OCR_MAX_SIDE = 1280


class DocumentError(ValueError):
    """A document could not be imported within the supported limits."""


class OCRRequired(Exception):
    """Text extraction needs the image recognition worker."""


@dataclass(frozen=True)
class Source:
    label: str
    start: int
    end: int


@dataclass(frozen=True)
class ExtractedDocument:
    text: str
    sources: list[Source]
    warnings: list[str]


def _decode(data):
    try:
        if data.startswith((b"\xff\xfe", b"\xfe\xff")):
            text = data.decode("utf-16")
        else:
            text = data.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise DocumentError("Save this text document as UTF-8 or UTF-16 with a byte-order mark.") from error
    if "\x00" in text:
        raise DocumentError("This file does not contain plain text.")
    return text


class _VisibleHTML(HTMLParser):
    blocks = frozenset("article blockquote br div h1 h2 h3 h4 h5 h6 li p section table tr".split())
    ignored = frozenset(("head", "script", "style", "template", "noscript"))

    def __init__(self):
        super().__init__()
        self.parts = []
        self.skip = []

    def handle_starttag(self, tag, attrs):
        if tag in self.ignored:
            self.skip.append(tag)
        elif not self.skip and tag in self.blocks:
            self.parts.append("\n\n")
        elif not self.skip and tag in {"td", "th"}:
            self.parts.append(" ")

    def handle_endtag(self, tag):
        if self.skip and self.skip[-1] == tag:
            self.skip.pop()
        elif not self.skip and tag in self.blocks:
            self.parts.append("\n\n")

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(re.sub(r"\s+", " ", data))


def _html(data):
    parser = _VisibleHTML()
    parser.feed(_decode(data))
    parser.close()
    return re.sub(r"\n(?:[ \t]*\n)+", "\n\n", "".join(parser.parts))


@lru_cache(maxsize=1)
def _ocr_model():
    import cv2
    from rapidocr_onnxruntime import RapidOCR

    # A short, wide image would otherwise be enlarged to the detector's minimum side.
    cv2.setNumThreads(1)
    return RapidOCR(
        intra_op_num_threads=1, inter_op_num_threads=1,
        det_limit_type="max", det_limit_side_len=OCR_MAX_SIDE, det_model_path=None,
        rec_batch_num=2, rec_model_path=None,
    )


def _ocr_lines(results):
    # OCR may detect separate words on one line with slightly different top edges.
    fragments = []
    for box, text, _score in results:
        left = min(point[0] for point in box)
        heights = [point[1] for point in box]
        top, bottom = min(heights), max(heights)
        fragments.append(((top + bottom) / 2, left, bottom - top, text))
    lines = []
    for middle, left, height, text in sorted(fragments):
        if lines and abs(middle - lines[-1][0]) <= min(height, lines[-1][1]) / 2:
            lines[-1][2].append((left, text))
        else:
            lines.append((middle, height, [(left, text)]))
    paragraphs = []
    previous = None
    for middle, height, words in lines:
        if previous and middle - previous[0] > 1.8 * max(height, previous[1]):
            paragraphs.append("")
        paragraphs.append(" ".join(text for _, text in sorted(words)))
        previous = (middle, height)
    return "\n".join(paragraphs)


def _read_image(image):
    import numpy as np
    from PIL import Image, ImageOps

    if image.width * image.height > 32_000_000:
        raise DocumentError("An image exceeds 32 megapixels. Resize it and upload it again.")
    longest_side = max(image.size)
    if longest_side > OCR_MAX_SIDE:
        size = tuple(max(1, round(side * OCR_MAX_SIDE / longest_side)) for side in image.size)
        image = image.resize(size, Image.Resampling.LANCZOS, reducing_gap=2.0)
    oriented = ImageOps.exif_transpose(image)
    if "A" in oriented.getbands() or "transparency" in oriented.info:
        oriented = oriented.convert("RGBA")
        background = Image.new("RGB", oriented.size, "white")
        background.paste(oriented, mask=oriented.getchannel("A"))
    else:
        background = oriented.convert("RGB")
    rgb = np.asarray(background)
    results, _ = _ocr_model()(rgb[:, :, ::-1].copy())
    return _ocr_lines(results or [])


def _image_pages(data):
    from PIL import Image

    with Image.open(io.BytesIO(data), formats=["PNG", "JPEG", "WEBP", "BMP", "TIFF"]) as image:
        count = getattr(image, "n_frames", 1)
        if count > MAX_OCR_PAGES:
            raise DocumentError(f"Upload at most {MAX_OCR_PAGES} image pages at a time.")
        for index in range(count):
            image.seek(index)
            yield f"Image {index + 1}" if count > 1 else "Image", _read_image(image)


def _pdf_pages(data, allow_ocr):
    import pypdfium2 as pdfium

    with pdfium.PdfDocument(data) as document:
        if len(document) > MAX_PAGES:
            raise DocumentError(f"Upload at most {MAX_PAGES} PDF pages at a time.")
        scanned = 0
        for index in range(len(document)):
            with closing(document[index]) as page:
                with closing(page.get_textpage()) as textpage:
                    if textpage.count_chars() > MAX_EXTRACTED_CHARS:
                        raise DocumentError("A PDF page exceeds the extracted text limit.")
                    text = textpage.get_text_bounded()
                if not any(character.isalpha() for character in text):
                    if not allow_ocr:
                        raise OCRRequired
                    scanned += 1
                    if scanned > MAX_OCR_PAGES:
                        raise DocumentError(f"Upload at most {MAX_OCR_PAGES} scanned PDF pages at a time.")
                    scale = min(2.2, OCR_MAX_SIDE / max(page.get_size()))
                    with closing(page.render(scale=scale, grayscale=True)) as bitmap:
                        text = _read_image(bitmap.to_pil())
                yield f"Page {index + 1}", text


def _xml(archive, name):
    from defusedxml.ElementTree import fromstring

    return fromstring(archive.read(name))


def _word_document(archive):
    word = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    root = _xml(archive, "word/document.xml")
    body = root.find(word + "body")
    if body is None:
        raise DocumentError("The Word document has no main body.")

    def paragraph_text(paragraph):
        layout = {word + "tab": " ", word + "br": "\n", word + "cr": "\n"}
        return "".join(
            node.text or "" if node.tag == word + "t" else layout.get(node.tag, "")
            for node in paragraph.iter()
        )

    paragraphs = []
    for block in body:
        if block.tag == word + "p":
            paragraphs.append(paragraph_text(block))
        elif block.tag == word + "tbl":
            for row in block.findall(word + "tr"):
                paragraphs.append(" | ".join(
                    " ".join(paragraph_text(p) for p in cell.iter(word + "p"))
                    for cell in row.findall(word + "tc")
                ).strip(" |"))
    yield "Document", "\n\n".join(filter(None, paragraphs))


def _slides(archive):
    slides = _xml(archive, "ppt/presentation.xml")
    relationships = _xml(archive, "ppt/_rels/presentation.xml.rels")
    by_id = {
        item.get("Id"): item.get("Target") for item in relationships
        if item.get("Type", "").endswith("/slide") and item.get("TargetMode") != "External"
    }
    relation_id = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
    ns = "{http://schemas.openxmlformats.org/presentationml/2006/main}"
    paragraph = "{http://schemas.openxmlformats.org/drawingml/2006/main}p"
    run_text = "{http://schemas.openxmlformats.org/drawingml/2006/main}t"
    slide_ids = list(slides.iter(ns + "sldId"))
    if len(slide_ids) > MAX_PAGES:
        raise DocumentError(f"Upload at most {MAX_PAGES} slides at a time.")
    for index, slide in enumerate(slide_ids, 1):
        target = by_id[slide.attrib[relation_id]]
        path = posixpath.normpath(target.lstrip("/") if target.startswith("/") else "ppt/" + target)
        root = _xml(archive, path)
        lines = ["".join(run.text or "" for run in item.iter(run_text)) for item in root.iter(paragraph)]
        yield f"Slide {index}", "\n\n".join(filter(None, lines))


def _worksheets(data):
    from openpyxl import load_workbook

    workbook = load_workbook(io.BytesIO(data), read_only=True, data_only=True, keep_links=False)
    try:
        if len(workbook.worksheets) > MAX_PAGES:
            raise DocumentError(f"Upload at most {MAX_PAGES} worksheets at a time.")
        for sheet in workbook.worksheets:
            if (sheet.max_column or 0) > 128 or (sheet.max_row or 0) > 4000:
                raise DocumentError("A sheet exceeds 128 columns or 4,000 rows. Upload only the relevant cells.")
            lines = []
            extracted = 0
            for row_number, row in enumerate(sheet.iter_rows(values_only=True), 1):
                if row_number > 4000:
                    raise DocumentError("A sheet exceeds 4,000 rows. Upload only the relevant rows.")
                if len(row) > 128:
                    raise DocumentError("A sheet exceeds 128 columns. Upload only the relevant columns.")
                values = ["" if cell is None else " ".join(str(cell).split()) for cell in row]
                if any(values):
                    line = " | ".join(values).rstrip()
                    extracted += (2 if lines else 0) + len(line)
                    if extracted > MAX_EXTRACTED_CHARS:
                        raise DocumentError("A sheet exceeds the 80,000-character import limit. Upload a smaller section.")
                    lines.append(line)
            label = " ".join(sheet.title.split())
            yield f"Sheet {label}", "\n\n".join([f"# Worksheet {label}", *lines]) if lines else ""
    finally:
        workbook.close()


def _office(extension, data):
    with ZipFile(io.BytesIO(data)) as archive:
        entries = archive.infolist()
        if len(entries) > 2048 or sum(entry.file_size for entry in entries) > MAX_ARCHIVE_BYTES:
            raise DocumentError("This Office document expands beyond the import limit.")
        if extension == ".docx":
            yield from _word_document(archive)
        elif extension == ".pptx":
            yield from _slides(archive)
        else:
            yield from _worksheets(data)


def _parts(extension, data, allow_ocr):
    if extension in TEXT:
        yield "Document", _decode(data)
    elif extension in HTML:
        yield "Document", _html(data)
    elif extension == ".pdf":
        yield from _pdf_pages(data, allow_ocr)
    elif extension in IMAGES:
        if not allow_ocr:
            raise OCRRequired
        yield from _image_pages(data)
    else:
        yield from _office(extension, data)


def extract_document(extension: str, data: bytes, *, allow_ocr: bool = True) -> ExtractedDocument:
    if extension not in FORMATS:
        raise DocumentError("Choose a PDF, Word, PowerPoint, Excel, text, HTML, or supported image file.")
    if not data:
        raise DocumentError("The file is empty.")
    segments, sources, warnings = [], [], []
    end = 0
    for label, raw_text in _parts(extension, data, allow_ocr):
        text = raw_text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "").strip()
        if not text:
            warnings.append(f"{label} yielded no readable text.")
            continue
        start = end + (2 if segments else 0)
        end = start + len(text)
        if end > MAX_EXTRACTED_CHARS:
            raise DocumentError("The document exceeds the 80,000-character import limit. Upload a smaller section.")
        segments.append(text)
        sources.append(Source(label, start, end))
    if not segments:
        raise DocumentError("No readable text was found. Try a clearer scan or a text-based copy.")
    return ExtractedDocument("\n\n".join(segments), sources, warnings)


def _worker(extension: str):
    data = sys.stdin.buffer.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        payload = {"error": "The file exceeds the 12 MiB upload limit."}
    else:
        try:
            with redirect_stdout(sys.stderr):
                payload = asdict(extract_document(extension, data))
        except DocumentError as error:
            payload = {"error": str(error)}
        except ImportError:
            payload = {"missing_dependency": True}
    sys.stdout.write(json.dumps(payload))


if __name__ == "__main__" and len(sys.argv) == 3 and sys.argv[1] == "--ocr-worker":
    _worker(sys.argv[2])
