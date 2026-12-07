import io
import unittest
from importlib.util import find_spec
from unittest.mock import patch
from zipfile import ZipFile

from fastapi.testclient import TestClient

from document_reader import MAX_UPLOAD_BYTES, OCR_MAX_SIDE, ExtractedDocument, OCRRequired, _ocr_lines, _read_image, extract_document
from review_app import _extract_reference, app


UPLOAD_HEADERS = {"Content-Type": "application/octet-stream"}


class DocumentUploadTests(unittest.TestCase):
    def test_hosted_ocr_uses_a_worker_after_releasing_semantic_models(self):
        result = ExtractedDocument("Scanned lines.", [], [])
        with patch.dict("os.environ", {"GROUNDCHECK_MODEL_RUNTIME": "onnx"}), \
                patch("review_app.extract_document", side_effect=OCRRequired), \
                patch("review_app.checker.release_models") as release, \
                patch("review_app._extract_with_ocr_worker", return_value=result) as worker:
            self.assertIs(_extract_reference(".png", b"image"), result)
        release.assert_called_once_with()
        worker.assert_called_once_with(".png", b"image")

    def test_ocr_keeps_neighboring_lines_together_and_separates_distant_blocks(self):
        def box(y):
            return [[0, y], [95, y], [95, y + 10], [0, y + 10]]

        output = _ocr_lines([(box(0), "The Orion scanner reads shipping labels.", 0.99),
                             (box(13), "It stores scan history locally.", 0.99),
                             (box(44), "Service and repair", 0.99)])
        self.assertEqual(output, "The Orion scanner reads shipping labels.\nIt stores scan history locally.\n\nService and repair")

    @unittest.skipUnless(find_spec("PIL") and find_spec("numpy"), "image parser dependencies required")
    def test_ocr_receives_bounded_images_with_white_transparency(self):
        from PIL import Image

        with Image.new("RGBA", (OCR_MAX_SIDE * 3, 1)) as image, \
                patch("document_reader._ocr_model") as model:
            model.return_value.return_value = ([], None)
            self.assertEqual(_read_image(image), "")
        pixels, = model.return_value.call_args.args
        self.assertEqual(pixels.shape, (1, OCR_MAX_SIDE, 3))
        self.assertTrue((pixels == 255).all())

    @unittest.skipUnless(find_spec("openpyxl"), "spreadsheet parser dependencies required")
    def test_excel_import_keeps_worksheet_boundaries_and_source_offsets(self):
        from openpyxl import Workbook

        workbook = Workbook()
        for tab in (workbook.active, workbook.create_sheet("South")):
            tab.append(["Item", "Quantity", "Status"])
            tab.append(["Orion scanner", 12, "Ready"])
        workbook.active.title = "North"
        buffer = io.BytesIO()
        workbook.save(buffer)
        workbook.close()
        result = extract_document(".xlsx", buffer.getvalue())
        self.assertEqual([part.label for part in result.sources], ["Sheet North", "Sheet South"])
        self.assertEqual([result.text[part.start:part.end].splitlines()[0] for part in result.sources],
                         ["# Worksheet North", "# Worksheet South"])

    def test_imported_text_becomes_checkable_reference(self):
        policy = "A receipt is required for café returns."
        with TestClient(app) as client:
            parsed = client.post("/api/documents/extract?extension=.txt", content=policy.encode(), headers=UPLOAD_HEADERS)
            self.assertEqual(parsed.status_code, 200, parsed.text)
            payload = parsed.json()
            self.assertEqual(payload["text"], policy)
            source, = payload["sources"]
            self.assertEqual(policy[source["start"]:source["end"]], policy)

            checked = client.post("/api/check", json={
                "reference": payload["text"], "answer": policy, "mode": "baseline",
            })
            self.assertEqual(checked.status_code, 200, checked.text)
            claim, = checked.json()["claims"]
            self.assertEqual(claim["verdict"], "Supported")
            self.assertEqual(claim["evidence"][0]["passage"]["text"], policy)

    def test_unsupported_and_unreadable_files_have_clear_errors(self):
        with TestClient(app) as client:
            for extension, content, status in ((".bin", b"data", 415), (".pdf", b"invalid", 422), (".txt", b"", 422)):
                with self.subTest(extension=extension):
                    if extension == ".pdf" and not find_spec("pypdfium2"):
                        continue
                    response = client.post(f"/api/documents/extract?extension={extension}", content=content, headers=UPLOAD_HEADERS)
                    self.assertEqual(response.status_code, status, response.text)
                    self.assertIn("message", response.json()["detail"])

    def test_html_import_uses_visible_text(self):
        data = b"<head><title>Header</title></head><p>Returns accepted within <b>30 days</b>.</p><script>ignore</script>"
        self.assertEqual(extract_document(".html", data).text, "Returns accepted within 30 days.")

    def test_upload_gate_blocks_wrong_content_type_and_oversized_upload(self):
        with TestClient(app) as client:
            path = "/api/documents/extract?extension=.txt"
            wrong_type = client.post(path, content=b"Policy text.", headers={"Content-Type": "text/plain"})
            oversized = client.post(path, content=b"", headers={**UPLOAD_HEADERS, "Content-Length": str(MAX_UPLOAD_BYTES + 1)})
            accepted = client.post(path, content=b"Policy text.", headers=UPLOAD_HEADERS)
        self.assertEqual(wrong_type.json()["detail"]["code"], "invalid_content_type")
        self.assertEqual(wrong_type.status_code, 415)
        self.assertEqual(oversized.status_code, 413)
        self.assertEqual(accepted.status_code, 200)
        for response in (wrong_type, oversized, accepted):
            self.assertEqual(response.headers["Cache-Control"], "no-store")
            self.assertEqual(response.headers["X-Content-Type-Options"], "nosniff")
            self.assertEqual(response.headers["X-Frame-Options"], "DENY")

    @unittest.skipUnless(find_spec("openpyxl"), "spreadsheet parser dependencies required")
    def test_workbook_with_excessive_row_extent_is_rejected(self):
        from openpyxl import Workbook

        workbook = Workbook()
        workbook.active["A4001"] = "Out of range"
        buffer = io.BytesIO()
        workbook.save(buffer)
        workbook.close()
        with TestClient(app) as client:
            response = client.post("/api/documents/extract?extension=.xlsx", content=buffer.getvalue(), headers=UPLOAD_HEADERS)
        self.assertEqual(response.status_code, 422, response.text)
        self.assertIn("4,000 rows", response.json()["detail"]["message"])

    @unittest.skipUnless(find_spec("defusedxml"), "document parser dependencies required")
    def test_word_import_keeps_text_and_tables_in_document_order(self):
        document = b"""<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
        <w:body>
          <w:p><w:r><w:t>Online returns</w:t></w:r></w:p>
          <w:tbl><w:tr>
            <w:tc><w:p><w:r><w:t>Deadline</w:t></w:r></w:p></w:tc>
            <w:tc><w:p><w:r><w:t>30 days</w:t></w:r></w:p></w:tc>
          </w:tr></w:tbl>
          <w:p><w:r><w:t>Receipt required.</w:t></w:r></w:p>
        </w:body></w:document>"""
        buffer = io.BytesIO()
        with ZipFile(buffer, "w") as archive:
            archive.writestr("word/document.xml", document)
        result = extract_document(".docx", buffer.getvalue())
        self.assertEqual(result.text, "Online returns\n\nDeadline | 30 days\n\nReceipt required.")
