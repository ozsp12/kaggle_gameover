"""Reference checker tests use deterministic responses, not network calls."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "paper"))
import check_dois as doi


class CitationTests(unittest.TestCase):
    def test_paper_coverage(self):
        entries = doi.inventory(doi.DEFAULT_TEX.read_text(encoding="utf-8"))
        self.assertEqual(len({key for key, _ in entries}), 24)
        self.assertEqual(sum(bool(value) for _, value in entries), 19)
        self.assertIn(("brier", "10.1175/1520-0493(1950)078<0001:VOFEIT>2.0.CO;2"), entries)

    def test_no_doi_and_offline(self):
        self.assertEqual(doi.audit(("reference", ""))["status"], "no_doi_listed")
        self.assertEqual(doi.audit(("reference", "10.1234/example"), offline=True)["status"],
                         "not_checked")

    @patch("check_dois.request", return_value=(200, "https://publisher.example/paper", "", None))
    def test_resolution(self, _):
        result = doi.audit(("reference", "10.1234/example"))
        self.assertEqual(result["status"], "resolved")
        self.assertEqual(result["http_status"], 200)

    @patch("check_dois.registry_match", return_value="Crossref")
    @patch("check_dois.request", return_value=(403, "https://publisher.example/paper", "Denied", None))
    def test_registration_with_blocked_publisher(self, *_):
        result = doi.audit(("reference", "10.1234/example"))
        self.assertEqual(result["status"], "registered_destination_unavailable")
        self.assertEqual(result["registry"], "Crossref")

    @patch("check_dois.registry_match", return_value="")
    @patch("check_dois.request", return_value=(None, "https://doi.org/example", "Timeout", None))
    def test_network_failure_is_inconclusive(self, *_):
        self.assertEqual(doi.audit(("reference", "10.1234/example"))["status"], "inconclusive")


if __name__ == "__main__":
    unittest.main()
