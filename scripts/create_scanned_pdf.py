
from pathlib import Path

import pymupdf


PROJECT_ROOT = Path(__file__).resolve().parent.parent

SOURCE_PDF = (
    PROJECT_ROOT
    / "data"
    / "documents"
    / "techmart_customer_guide.pdf"
)

OUTPUT_PDF = (
    PROJECT_ROOT
    / "data"
    / "documents"
    / "techmart_scanned_test.pdf"
)


def create_scanned_pdf() -> None:
    if not SOURCE_PDF.exists():
        raise FileNotFoundError(SOURCE_PDF)

    scanned_pdf = pymupdf.open()

    with pymupdf.open(SOURCE_PDF) as source_pdf:
        for source_page in source_pdf:
            # Render original page as a raster image
            pixmap = source_page.get_pixmap(dpi=200)

            # Create a new blank PDF page
            new_page = scanned_pdf.new_page(
                width=source_page.rect.width,
                height=source_page.rect.height
            )

            # Embed only the image, not the original text
            new_page.insert_image(
                new_page.rect,
                pixmap=pixmap
            )

    scanned_pdf.save(OUTPUT_PDF)
    scanned_pdf.close()

    print("Scanned test PDF created successfully!")
    print(f"Output: {OUTPUT_PDF}")


if __name__ == "__main__":
    create_scanned_pdf()
