import csv
import hashlib
import re
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path


class Release(unittest.TestCase):
    def test_sources(self):
        hashes = {
            "gold_v19_meta_core": "c54205adb85520f4d55d67a766cf8bf511952f4f00fbcaefb0c55f6176597776",
            "v23_rank": "91d9b14346b968f3179c11b727a4ede0abe78a2fc565d25965e727215960a7c6",
            "v24_rank": "10d983559c0fdfd030719776f3a58b393ae8311062aeb301c97785963ddc2284",
            "v44_rank": "03958aaac5189f3ecc2804762009ad6fc88382223435ce2370187334e6ac61a2",
        }
        for stem, digest in hashes.items():
            source = Path(f"solution/{stem}.py").read_bytes()
            self.assertEqual(hashlib.sha256(source).hexdigest(), digest)

    def test_references(self):
        for doc in [Path("README.md"), *Path("docs").glob("*.md")]:
            for link in re.findall(r"\]\(([^)]+)\)", doc.read_text()):
                if not link.startswith(("https://", "#")):
                    self.assertTrue((doc.parent / link.split("#")[0]).exists(), (doc, link))

    def test_graph(self):
        graph = ET.parse("docs/scores.svg")
        points = graph.findall(".//{http://www.w3.org/2000/svg}circle")
        with open("evidence/submissions.csv") as ledger:
            entries = list(csv.DictReader(ledger))
        self.assertEqual(len(entries), len(points))
        for row, circle in zip(entries, points):
            self.assertIn(row["submission"], "".join(circle.itertext()))
            self.assertAlmostEqual(float(circle.attrib["cx"]), 72 + 7000*(float(row["public"])-.44))
            self.assertAlmostEqual(float(circle.attrib["cy"]), 395 - 2900*(float(row["private"])-.33))
