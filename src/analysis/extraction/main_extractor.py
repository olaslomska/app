"""
Tutaj znajdują się funkcje odpowiedzialne za ekstrakcję danych z PDF do jsona (surprise, surprise).
W przyszłości proponuje to przenieść jako metody struktury zamiast oddzielnych funkcji do wszystkiego
"""

import os
import fitz  # PyMuPDF
import statistics
import logging
from pypdf import PdfReader
from analysis.extraction.raw_extraction.pdf_figures import embedded_pdf_regions, visible_drawings

from analysis.extraction.raw_extraction.bare_struct import (
    DocumentData,
    PageData,
)

from analysis.extraction.raw_extraction.geometry import GeometryClassifier

from analysis.extraction.raw_extraction.image_extractor import (
    extract_raster_images,
    extract_vector_graphics,
    extract_embedded_pdf_figures,
    merge_fragment_images,

)

from analysis.extraction.raw_extraction.table_extractor import (
    extract_apa_tables,
    extract_captioned_rule_tables,
    extract_lineless_tables,
    extract_tables,
)

from analysis.extraction.raw_extraction.text_extractor import (
    merge_same_row_inline_math_blocks,
    parse_text_block,
)
from analysis.extraction.raw_extraction.front_and_back_matter import (
    TableOfContentsExtractor, 
    TableOfFiguresExtractor, 
    TableOfTablesExtractor
)


# from pdf_diploma_checker.src.analysis.extraction.bare_struct import DocumentData, PageData, TextBlock, TextLine, TextSpan, ImageInfo, TableInfo, TocData, TocEntry, TofData, TofEntry, TotData, TotEntry
# from src.analysis.extraction.bare_struct import DocumentData, PageData, TextBlock, TextLine, TextSpan, ImageInfo, TableInfo, TocData, TocEntry, TofData, TofEntry, TotData, TotEntry

def extractPDF(file_path: str) -> DocumentData:
    current_span_id = 0
    if not os.path.exists(file_path):
        # TODO:tutaj jakis wyjatek
        print("plik nie istnieje")
        return

    geometry_classifier = GeometryClassifier()
    #Chceck for 'images' folder existance
    os.makedirs("images", exist_ok=True)

    #Remove images from previous PDF extraction
    for filename in os.listdir("images"):
        file_to_delete = os.path.join("images", filename)
        try:
            if os.path.isfile(file_to_delete):
                os.remove(file_to_delete)
        except Exception as e:
            print(f"Nie udało się usunąć starego pliku {file_to_delete}: {e}")

    # TODO: dalsza walidacja
    doc = fitz.open(file_path)
    try:
        form_reader = PdfReader(file_path, strict=False)
    except Exception:
        logging.getLogger(__name__).exception("Could not inspect PDF form resources")
        form_reader = None
    metadata = doc.metadata
    document_data = DocumentData(metadata=metadata)

    # Priorytet dla wykrywania tabel i obrazów na górze lub dole (z reguły jest to stałe dla pracy)
    detected_priority = None
    detected_img_priority = "below"
    # Do wykrycia interlinii
    all_spacings = []

    for page_index, page in enumerate(doc):
        raw_dict = page.get_text("dict", sort = True)
        word_list = page.get_text("words", sort = True)
        p_width = page.rect.width
        p_height = page.rect.height

        page_format, page_orientation = geometry_classifier.check_page_format(p_width, p_height)

        blank_page = True

        cur_page = PageData(
            number=page_index,  # + 1 zostało usunięte, jako że strona tytułowa nie powinna być wliczana do numeracji
            width=p_width,
            height=p_height,
            margins=geometry_classifier.calculate_margins(raw_dict["blocks"], p_width, p_height),
            text_blocks=[],
            images=[],
            orientation=page_orientation,
            format=page_format,
            is_blank=True,
        )

        drawings = visible_drawings(page)

        font_sizes = [
            span["size"]
            for b in raw_dict["blocks"] if b["type"] == 0
            for line in b.get("lines", [])
            for span in line.get("spans", [])
        ]
        dominant_font_size = statistics.mode(font_sizes) if font_sizes else None

        # table_bboxes = extract_tables(page, drawings, cur_page)
        last_block_btmline = None  # Ostatnia linia w bloku - do interlinii
        prev_was_fn = False
        under_rule = geometry_classifier.blocks_under_footnote_rule(raw_dict["blocks"], drawings, p_height)

        # Najpierw wyciągamy wszystkie bloki tekstowe ze strony
        for block in raw_dict["blocks"]:
            # typ 0 to tekst, typ 1 to obraz
            if block["type"] == 0:
                is_ftr = geometry_classifier.is_footer(block, p_height, page_index + 1)
                is_fn = geometry_classifier.is_footnote(block, p_height, dominant_font_size, prev_was_fn) \
                    or (not is_ftr and any(block is footnote for footnote in under_rule))
                prev_was_fn = is_fn
                text_block, last_block_btmline, current_span_id = parse_text_block(
                    block,
                    word_list,
                    p_width,
                    cur_page.margins,
                    last_block_btmline,
                    current_span_id,
                    all_spacings,
                    is_ftr,
                    is_fn,
                )

                if text_block.lines:
                    cur_page.text_blocks.append(text_block)
                    if not is_ftr and not is_fn:
                        blank_page = False

        cur_page.text_blocks = merge_same_row_inline_math_blocks(cur_page.text_blocks)

        # Dopiero po zebraniu tekstu procesujemy obrazy rastrowe, aby opisy pod nimi były już dostępne
        detected_img_priority = extract_raster_images(
            blocks=raw_dict["blocks"],
            drawings=drawings,
            page_width=p_width,
            page_height=p_height,
            page_index=page_index,
            cur_page=cur_page,
            priority_side=detected_img_priority,
        )

        before_forms = len(cur_page.images)
        detected_img_priority = extract_embedded_pdf_figures(page, page_index, cur_page, detected_img_priority,
                                                            embedded_pdf_regions(form_reader, page_index, page))
        form_regions = [image.bbox for image in cur_page.images[before_forms:]]
        # An included PDF is already one complete figure. Re-clustering its paths
        # can join it to its neighbour or misclassify a chart grid as a table.
        drawings = [drawing for drawing in drawings if not any(
            region[0] - 0.5 <= drawing["rect"].x0 and region[1] - 0.5 <= drawing["rect"].y0
            and region[2] + 0.5 >= drawing["rect"].x1 and region[3] + 0.5 >= drawing["rect"].y1
            for region in form_regions)]

        if all_spacings:  # Znajdywanie średniej interlinii wykorzystywanej w pliku
            for s in range(len(all_spacings)):
                all_spacings[s] = round(all_spacings[s], 1)
            mode = statistics.mode(all_spacings)
            document_data.metadata["avarge_line_spacing"] = mode

        table_bboxes, detected_priority = extract_tables(
            page, drawings, cur_page, detected_priority
        )

        apa_bboxes, detected_priority = extract_apa_tables(
            page, drawings, cur_page, table_bboxes, detected_priority
        )

        rule_bboxes, detected_priority = extract_captioned_rule_tables(
            page, drawings, cur_page, table_bboxes + apa_bboxes, detected_priority
        )

        existing_for_lineless = table_bboxes + apa_bboxes + rule_bboxes
        lineless_bboxes, detected_priority = extract_lineless_tables(
            page, cur_page, existing_for_lineless, detected_priority
        )

        all_table_bboxes = table_bboxes + apa_bboxes + rule_bboxes + lineless_bboxes
        if all_table_bboxes:
            blank_page = False
        detected_img_priority = extract_vector_graphics(
            page,
            drawings,
            page_index,
            all_table_bboxes,
            cur_page,
            detected_img_priority,
        )
        merge_fragment_images(page, cur_page)
        if len(cur_page.images) > 0:
            blank_page = False
        cur_page.is_blank = blank_page
        document_data.pages.append(cur_page)

    toc_extractor = TableOfContentsExtractor()
    tof_extractor = TableOfFiguresExtractor()
    tot_extractor = TableOfTablesExtractor()

    document_data.toc = toc_extractor.extract(doc, document_data.pages)
    document_data.tof = tof_extractor.extract(
        document_data.pages, document_data.toc.page_nums if document_data.toc else []
    )
    document_data.tot = tot_extractor.extract(
        document_data.pages, document_data.toc.page_nums if document_data.toc else []
    )
    if form_reader is not None:
        form_reader.close()
    doc.close()
    return document_data