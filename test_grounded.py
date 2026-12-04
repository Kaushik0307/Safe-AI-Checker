import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import grounded


class GroundedTests(unittest.TestCase):
    def test_demo_claims_and_evidence(self):
        receipt = "A receipt is required for every return."
        deadline = "Customers may return unopened items within 30 days of delivery."
        changed_deadline = "Customers may return unopened items within 60 days of delivery."
        expected = {
            "Supported": [grounded.ClaimVerdict(receipt, "Supported", receipt)],
            "Unsupported": [grounded.ClaimVerdict(changed_deadline, "Unsupported", None)],
            "Mixed": [
                grounded.ClaimVerdict(deadline, "Supported", deadline),
                grounded.ClaimVerdict("Return shipping is free.", "Unsupported", None),
            ],
        }

        self.assertEqual([label for label, _ in grounded._DEMO_EXAMPLES], list(expected))
        for label, answer in grounded._DEMO_EXAMPLES:
            with self.subTest(example=label):
                self.assertEqual(
                    grounded.check_grounding(grounded._DEMO_REFERENCE, answer),
                    expected[label],
                )

    def test_custom_files_cli(self):
        reference = (
            "1. Keep the café receipt\n\n"
            "Each file must be at most 2.5 GB. The download limit is 5 MB.\n"
        )
        answer = (
            "7.   keep  the café receipt.\n\n"
            "Each file must be at most 2.5 GB. "
            "The download limit is 5 MB. The download limit is 5 Mb.\n"
        )
        script = Path(grounded.__file__).resolve()

        with tempfile.TemporaryDirectory() as directory:
            policy_file = Path(directory) / "policy.txt"
            answer_file = Path(directory) / "answer.txt"
            policy_file.write_text(reference, encoding="utf-8")
            answer_file.write_text(answer, encoding="utf-8")
            result = subprocess.run(
                [
                    sys.executable, "-X", "utf8", str(script),
                    "--reference", str(policy_file), "--answer", str(answer_file),
                ],
                capture_output=True,
                encoding="utf-8",
            )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.splitlines(), [
            "1. Supported: 7.   keep  the café receipt.",
            '   Evidence: "1. Keep the café receipt"',
            "2. Supported: Each file must be at most 2.5 GB.",
            '   Evidence: "Each file must be at most 2.5 GB."',
            "3. Supported: The download limit is 5 MB.",
            '   Evidence: "The download limit is 5 MB."',
            "4. Unsupported: The download limit is 5 Mb.",
            "   No matching passage in the supplied reference.",
        ])
