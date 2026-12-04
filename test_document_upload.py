import io
import unittest
from importlib.util import find_spec
from zipfile import ZipFile

from fastapi.testclient import TestClient

from document_reader import extract_document
from review_app import app


class DocumentUploadTests(unittest.TestCase):
    def test_imported_text_becomes_checkable_reference(self):
        policy = "A receipt is required for café returns."
        with TestClient(app) as client:
            parsed = client.post("/api/documents/extract?extension=.txt", content=policy.encode())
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
                    response = client.post(f"/api/documents/extract?extension={extension}", content=content)
                    self.assertEqual(response.status_code, status, response.text)
                    self.assertIn("message", response.json()["detail"])

    def test_html_import_uses_visible_text(self):
        data = b"<head><title>Header</title></head><p>Returns accepted within <b>30 days</b>.</p><script>ignore</script>"
        self.assertEqual(extract_document(".html", data).text, "Returns accepted within 30 days.")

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
