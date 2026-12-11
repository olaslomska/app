"""Tables ruled only by horizontal lines whose caption ends right above the top rule (LaTeX booktabs, 1-2 pt) are
extracted with their columns, so their cells never reach the linguistic checks as a paragraph."""

import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

import fitz

from analysis.extraction.linguistics_conversion.converter_linguistics_clean import (
    PDFMapper,
)
from analysis.extraction.main_extractor import extractPDF


def _draw_tight_caption_table(page, x0, y0, x1, caption, rows, col_xs):
    # the caption baseline 3.5 pt above the top rule: its box ends about 1.6 pt above it, as booktabs sets it
    page.insert_text((x0, y0 - 3.5), caption, fontsize=9, fontname="helv")
    page.draw_line((x0, y0), (x1, y0), width=0.8)
    for cx, text in zip(col_xs, rows[0]):
        page.insert_text((cx, y0 + 13), text, fontsize=9, fontname="helv")
    midrule_y = y0 + 20
    page.draw_line((x0, midrule_y), (x1, midrule_y), width=0.5)
    y = midrule_y + 13
    for row in rows[1:]:
        for cx, text in zip(col_xs, row):
            page.insert_text((cx, y), text, fontsize=9, fontname="helv")
        y += 14
    page.draw_line((x0, y - 4), (x1, y - 4), width=0.8)
    return y


class CaptionedRuleTableTest(unittest.TestCase):
    def test_two_tables_with_captions_tight_above_the_top_rule(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "tight_caption.pdf")
            doc = fitz.open()
            page = doc.new_page()
            _draw_tight_caption_table(
                page,
                x0=99.3,
                y0=120.0,
                x1=514.3,
                caption="Tabela 4.3. Porownanie plytek z mikrokontrolerami.",
                rows=[
                    ["Kryterium", "ESP32 DevKit", "Arduino Nano", "Raspberry Pi Pico"],
                    ["Pamiec RAM", "520 KB SRAM", "2 KB SRAM", "264 KB SRAM"],
                    ["Cena", "ok. 30 zl", "ok. 30 zl", "ok. 27 zl"],
                ],
                col_xs=[105.0, 218.0, 321.0, 418.0],
            )
            page.insert_text((99.3, 230), "Parametry sterownika przedstawia tabela 4.4.", fontsize=10, fontname="helv")
            # the second table's caption lies within 2 pt of its rule too: the two groups of rules must stay apart
            _draw_tight_caption_table(
                page,
                x0=99.3,
                y0=270.0,
                x1=514.3,
                caption="Tabela 4.4. Wybrane parametry sterownika.",
                rows=[["Parametr", "Wartosc"], ["Liczba kanalow PWM", "16"], ["Rozdzielczosc", "12 bitow"]],
                col_xs=[105.0, 320.0],
            )
            doc.save(path)
            doc.close()

            dd = extractPDF(path)
            tables = sorted(dd.pages[0].tables, key=lambda t: t.bbox[1])
            self.assertEqual([t.table_type for t in tables], ["apa", "apa"])
            self.assertEqual([t.col_count for t in tables], [4, 2])
            self.assertEqual([t.row_count for t in tables], [3, 3])
            self.assertTrue(tables[0].description.startswith("Tabela 4.3."))
            self.assertTrue(tables[1].description.startswith("Tabela 4.4."))

            mapped = PDFMapper().map_to_schema(dd)
            text = " ".join(getattr(b, "content", "") for b in mapped.logical_blocks)
            self.assertNotIn("SRAM", text)
            self.assertIn("Parametry sterownika przedstawia tabela 4.4.", text)
            descriptions = [b for b in mapped.logical_blocks if b.type == "table_description"]
            self.assertEqual(len(descriptions), 2)


if __name__ == "__main__":
    unittest.main()
