
from pathlib import Path
import re
import textwrap

import pymupdf


PROJECT_ROOT = Path(__file__).resolve().parent.parent

SOURCE_MD = (
    PROJECT_ROOT
    / "data"
    / "guides"
    / "device_care_manual.md"
)

OUTPUT_PDF = (
    PROJECT_ROOT
    / "data"
    / "documents"
    / "techmart_device_care_manual.pdf"
)

PAGE_WIDTH = 595
PAGE_HEIGHT = 842

LEFT_MARGIN = 45
TOP_MARGIN = 55
BOTTOM_MARGIN = 45

FONT_SIZE = 9
LINE_HEIGHT = 14


def clean_markdown(line: str) -> str:
    line = line.replace("**", "")
    line = re.sub(r"^#{1,6}\s*", "", line)
    return line.strip()


def create_scanned_manual() -> None:
    if not SOURCE_MD.exists():
        raise FileNotFoundError(SOURCE_MD)

    content = SOURCE_MD.read_text(encoding="utf-8")

    digital_pdf = pymupdf.open()

    page = digital_pdf.new_page(
        width=PAGE_WIDTH,
        height=PAGE_HEIGHT
    )

    y = TOP_MARGIN

    for original_line in content.splitlines():
        line = clean_markdown(original_line)

        if not line:
            y += LINE_HEIGHT
            continue

        wrapped_lines = textwrap.wrap(
            line,
            width=85,
            break_long_words=False,
            break_on_hyphens=False
        )

        for wrapped_line in wrapped_lines:
            if y > PAGE_HEIGHT - BOTTOM_MARGIN:
                page = digital_pdf.new_page(
                    width=PAGE_WIDTH,
                    height=PAGE_HEIGHT
                )
                y = TOP_MARGIN

            page.insert_text(
                (LEFT_MARGIN, y),
                wrapped_line,
                fontsize=FONT_SIZE,
                fontname="helv"
            )

            y += LINE_HEIGHT

    # Convert digital pages into image-only pages.
    scanned_pdf = pymupdf.open()

    for digital_page in digital_pdf:
        pixmap = digital_page.get_pixmap(dpi=200)

        new_page = scanned_pdf.new_page(
            width=digital_page.rect.width,
            height=digital_page.rect.height
        )

        new_page.insert_image(
            new_page.rect,
            pixmap=pixmap
        )

    OUTPUT_PDF.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    scanned_pdf.save(OUTPUT_PDF)

    print("Scanned manual created successfully!")
    print(f"Pages: {len(scanned_pdf)}")
    print(f"Output: {OUTPUT_PDF}")

    scanned_pdf.close()
    digital_pdf.close()


if __name__ == "__main__":
    create_scanned_manual()
