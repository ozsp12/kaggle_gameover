"""Reference checker tests use deterministic responses, not network calls."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "paper" / "references"))
import check_dois as doi


class CitationTests(unittest.TestCase):
    def test_paper_coverage(self):
        entries = doi.inventory(doi.DEFAULT_TEX.read_text(encoding="utf-8"))
        self.assertEqual(len({key for key, _ in entries}), 24)
        self.assertEqual(sum(bool(value) for _, value in entries), 19)
        self.assertIn(("brier", "10.1175/1520-0493(1950)078<0001:VOFEIT>2.0.CO;2"), entries)

    def test_bibtex_matches_manuscript(self):
        tex = doi.DEFAULT_TEX.read_text(encoding="utf-8")
        bib = doi.DEFAULT_BIB.read_text(encoding="utf-8")
        entries = doi.check_consistency(tex, bib)
        self.assertEqual(len(entries), 24)
        self.assertEqual(sum(bool(value[0]) for value in entries.values()), 19)
        self.assertIn("web.archive.org", entries["brier"][1])
        with self.assertRaises(ValueError):
            doi.check_consistency(tex, bib.replace("10.1126/sciadv.adk3452", "10.1234/wrong"))

    @patch("check_dois.check_pdf", return_value=("pdf_reachable", 200, "https://example.org/paper.pdf", ""))
    def test_manual_and_alternative_evidence_are_separate(self, _):
        row = doi.audit(("reference", "10.1234/example"), offline=True)
        row = doi.enrich(row, {"reference": ("10.1234/example", "https://example.org/paper.pdf")},
                         {"reference": {"status": "accessible_reported", "date": "2026-12-25",
                                        "source": "Reported by director"}}, 10, False)
        self.assertEqual(row["status"], "not_checked")
        self.assertEqual(row["manual_status"], "accessible_reported")
        self.assertEqual(row["alternative_status"], "pdf_reachable")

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
