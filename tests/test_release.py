"""Deterministic regression checks for the frozen round-five release."""
import csv
import re
import sys
import unittest
from collections import Counter
from decimal import Decimal
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
sys.path.insert(0, str(ROOT / "src"))
from scoreboard import read_report, render, tables  # noqa: E402

D = Decimal
OUTCOMES = {"melhor": "ahead", "empate": "tie", "pior": "behind"}
PAPER = ROOT / "paper" / "Kaggle_Game_Over_Article_v16.tex"


def rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def oriented_margin(score, reference, direction):
    if direction not in {"min", "max"} or reference <= 0:
        raise ValueError("Invalid direction or reference")
    value = (score - reference) / reference * 100
    return value if direction == "max" else -value


def outcome(margin):
    return "ahead" if margin > 0 else "behind" if margin < 0 else "tie"


class ReleaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.attempts = rows(ASSETS / "attempts.csv")
        cls.scoreboard = rows(ASSETS / "scoreboard.csv")
        cls.rounds = rows(ASSETS / "rounds.csv")
        cls.display = rows(ASSETS / "figures" / "scorecard.csv")

    def test_archive_manifest(self):
        lines = (ASSETS / "SHA256SUMS").read_text().splitlines()
        self.assertEqual(len(lines), 45)
        self.assertEqual(len(set(lines)), len(lines))
        for line in lines:
            expected, relative = line.split(maxsplit=1)
            with self.subTest(file=relative):
                self.assertEqual(sha256((ASSETS / relative).read_bytes()).hexdigest(), expected)

    def test_embedded_report(self):
        for name, expected in tables(read_report()).items():
            self.assertEqual((ASSETS / name).read_bytes(), render(expected))

    def test_margin_direction_fixtures(self):
        self.assertEqual(oriented_margin(D("90"), D("100"), "min"), D("10"))
        self.assertEqual(oriented_margin(D("90"), D("100"), "max"), D("-10"))
        self.assertEqual(outcome(oriented_margin(D("100"), D("100"), "max")), "tie")
        with self.assertRaises(ValueError):
            oriented_margin(D("1"), D("0"), "min")

    def test_attempts_and_margins(self):
        self.assertEqual(len(self.attempts), 36)
        self.assertEqual(len({(r["round"], r["slug"]) for r in self.attempts}), 36)
        expected_refs = {r["slug"]: (r["champion"], r["direction"]) for r in self.scoreboard}
        for r in self.attempts:
            with self.subTest(round=r["round"], task=r["slug"]):
                self.assertEqual((r["champion"], r["direction"]), expected_refs[r["slug"]])
                m = oriented_margin(D(r["score"]), D(r["champion"]), r["direction"])
                self.assertLessEqual(abs(m - D(r["advantage_pct"])), D("0.0000000005"))
                self.assertEqual(outcome(m), OUTCOMES[r["result"]])

    def test_round_totals_and_last_recorded_scores(self):
        self.assertEqual(len(self.rounds), 5)
        self.assertEqual([int(r["attempts"]) for r in self.rounds], [10, 8, 6, 6, 6])
        latest = {}
        for round_row in self.rounds:
            r = int(round_row["round"])
            new = [a for a in self.attempts if int(a["round"]) == r]
            latest.update({a["slug"]: a for a in new})
            tally = Counter(OUTCOMES[a["result"]] for a in latest.values())
            self.assertEqual(len(latest), 10)
            self.assertEqual(len(new), int(round_row["attempts"]))
            self.assertEqual(len(latest) - len(new), int(round_row["carried"]))
            self.assertEqual([tally[k] for k in ("ahead", "tie", "behind")],
                             [int(round_row[k]) for k in ("better", "tied", "worse")])
        for row in self.scoreboard:
            original = latest[row["slug"]]
            self.assertEqual(row["last_round"], original["round"])
            self.assertEqual(row["score"], original["score"])

    def test_transition_counts(self):
        groups = {"prediction": [0, 0], "optimization": [0, 0]}
        optimization = {"santas-stolen-sleigh", "traveling-santa-2018-prime-paths",
                        "santa-workshop-tour-2019", "santa-2025"}
        last = {}
        for r in sorted(self.attempts, key=lambda a: int(a["round"])):
            slug = r["slug"]
            m = oriented_margin(D(r["score"]), D(r["champion"]), r["direction"])
            if slug in last:
                counter = groups["optimization" if slug in optimization else "prediction"]
                counter[0] += int(m > last[slug])
                counter[1] += 1
            last[slug] = m
        self.assertEqual(groups, {"prediction": [11, 13], "optimization": [13, 13]})

    def test_english_scorecard(self):
        self.assertEqual(len(self.display), len(self.scoreboard))
        archive = {r["slug"]: r for r in self.scoreboard}
        self.assertEqual({r["slug"] for r in self.display}, set(archive))
        for r in self.display:
            old = archive[r["slug"]]
            for key in ("score", "champion", "direction", "advantage_pct", "last_round", "submission", "url"):
                self.assertEqual(r[key], old[key])
            self.assertEqual(r["result"], OUTCOMES[old["result"]])
        self.assertEqual(Counter(r["result"] for r in self.display),
                         {"ahead": 3, "tie": 1, "behind": 6})

    def test_m5_alternative_tally(self):
        candidates = {r["method"]: D(r["WRMSSE"]) for r in rows(ASSETS / "m5" / "summary.csv")}
        m5 = next(r for r in self.scoreboard if r["slug"] == "m5-forecasting-accuracy")
        self.assertEqual(candidates["bottomup"], D(m5["score"]))
        self.assertEqual(candidates["hybrid"], D("0.533908734509"))
        tally = Counter(r["result"] for r in self.display)
        self.assertGreater(candidates["hybrid"], D(m5["champion"]))
        tally["ahead"] -= 1
        tally["behind"] += 1
        self.assertEqual(tally, {"ahead": 2, "tie": 1, "behind": 7})

    def test_paper_score_table(self):
        tex = PAPER.read_text(encoding="utf-8")
        table = tex.split(r"\label{tab:board}", 1)[1].split(r"\end{tabular}", 1)[0]
        pattern = re.compile(r"\\href\{https://www\.kaggle\.com/c/([^}]+)\}\{[^}]+\}\s*"
                             r"&[^&]+&([\d,.]+)&([\d,.]+)&(\d+)&\$([+\-\d.]+)\$")
        parsed = dict((slug, (win, proj, rnd, margin))
                      for slug, win, proj, rnd, margin in pattern.findall(table))
        self.assertEqual(set(parsed), {r["slug"] for r in self.scoreboard})
        for row in self.scoreboard:
            slug = row["slug"]
            winner, project, rnd, margin = parsed[slug]
            scale = D(10**9 if slug == "santas-stolen-sleigh" else
                      10**6 if slug == "traveling-santa-2018-prime-paths" else 1)
            for printed, exact in ((winner, row["champion"]), (project, row["score"])):
                self.assertLessEqual(abs(D(printed.replace(",", "")) - D(exact) / scale),
                                     D("0.0000005"))
            self.assertEqual(rnd, row["last_round"])
            self.assertLessEqual(abs(D(margin) - D(row["advantage_pct"])), D("0.00005"))

    def test_readme_score_table_and_pdf(self):
        content = (ROOT / "README.md").read_text(encoding="utf-8")
        lines = [l.split("|")[1:-1] for l in content.splitlines()
                 if l.startswith("| [") and "kaggle.com/c/" in l]
        self.assertEqual(len(lines), 10)
        refs = {r["slug"]: r for r in self.scoreboard}
        for cells in lines:
            slug = re.search(r"/c/([^)]*)", cells[0]).group(1)
            row = refs[slug]
            self.assertEqual("↑" in cells[2], row["direction"] == "max")
            scale = D(10**9 if slug == "santas-stolen-sleigh" else
                      10**6 if slug == "traveling-santa-2018-prime-paths" else 1)
            for shown, key in ((cells[3], "champion"), (cells[4], "score")):
                value = D(shown.strip().replace(",", ""))
                half_unit = D(5).scaleb(value.as_tuple().exponent - 1)
                self.assertLessEqual(abs(value - D(row[key]) / scale), half_unit)
            margin = D(cells[5].replace("*", "").replace("%", "").strip())
            self.assertLessEqual(abs(margin - D(row["advantage_pct"])), D("0.005"))
        self.assertTrue(PAPER.with_suffix(".pdf").read_bytes().startswith(b"%PDF-"))
        self.assertIn("paper/Kaggle_Game_Over_Article_v16.pdf", content)


if __name__ == "__main__":
    unittest.main()
