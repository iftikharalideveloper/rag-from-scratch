
from pathlib import Path
import textwrap

import pymupdf


PROJECT_ROOT = Path(__file__).resolve().parent.parent

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "documents"
    / "techmart_customer_guide.pdf"
)

PAGE_WIDTH = 595
PAGE_HEIGHT = 842

MARGIN = 55
CONTENT_WIDTH = PAGE_WIDTH - (MARGIN * 2)

FONT_REGULAR = "helv"
FONT_BOLD = "hebo"

TITLE_SIZE = 25
HEADING_SIZE = 15
BODY_SIZE = 10
LINE_HEIGHT = 16


class PDFBuilder:
    def __init__(self):
        self.document = pymupdf.open()
        self.page = None
        self.y = 0
        self.page_number = 0
        self.new_page()

    def new_page(self):
        self.page = self.document.new_page(
            width=PAGE_WIDTH,
            height=PAGE_HEIGHT,
        )

        self.page_number += 1
        self.y = MARGIN

        # Header
        self.page.insert_text(
            (MARGIN, 32),
            "TECHMART | CUSTOMER GUIDE",
            fontname=FONT_BOLD,
            fontsize=9,
        )

        self.page.draw_line(
            (MARGIN, 42),
            (PAGE_WIDTH - MARGIN, 42),
            color=(0.5, 0.5, 0.5),
            width=0.5,
        )

    def add_footer(self):
        self.page.draw_line(
            (MARGIN, PAGE_HEIGHT - 45),
            (PAGE_WIDTH - MARGIN, PAGE_HEIGHT - 45),
            color=(0.5, 0.5, 0.5),
            width=0.5,
        )

        self.page.insert_text(
            (MARGIN, PAGE_HEIGHT - 28),
            f"TechMart Customer Guide | Page {self.page_number}",
            fontname=FONT_REGULAR,
            fontsize=8,
        )

    def ensure_space(self, required_height):
        if self.y + required_height > PAGE_HEIGHT - 65:
            self.add_footer()
            self.new_page()

    def wrap_text(self, text, font_size, font_name):
        words = text.split()
        lines = []
        current_line = ""

        for word in words:
            candidate = (
                f"{current_line} {word}".strip()
            )

            width = pymupdf.get_text_length(
                candidate,
                fontname=font_name,
                fontsize=font_size,
            )

            if width <= CONTENT_WIDTH:
                current_line = candidate
            else:
                if current_line:
                    lines.append(current_line)

                current_line = word

        if current_line:
            lines.append(current_line)

        return lines

    def add_paragraph(
        self,
        text,
        font_size=BODY_SIZE,
        font_name=FONT_REGULAR,
        spacing=8,
    ):
        lines = self.wrap_text(
            text,
            font_size,
            font_name,
        )

        for line in lines:
            self.ensure_space(LINE_HEIGHT)

            self.page.insert_text(
                (MARGIN, self.y),
                line,
                fontname=font_name,
                fontsize=font_size,
            )

            self.y += LINE_HEIGHT

        self.y += spacing

    def add_title(self, text):
        self.ensure_space(55)

        self.add_paragraph(
            text,
            font_size=TITLE_SIZE,
            font_name=FONT_BOLD,
            spacing=12,
        )

    def add_heading(self, text):
        self.ensure_space(40)

        self.y += 8

        self.add_paragraph(
            text,
            font_size=HEADING_SIZE,
            font_name=FONT_BOLD,
            spacing=5,
        )

    def add_bullet(self, text):
        self.add_paragraph(
            f"- {text}",
            font_size=BODY_SIZE,
            spacing=3,
        )

    def save(self, output_file):
        self.add_footer()

        output_file.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.document.set_metadata({
            "title": "TechMart Customer Guide",
            "author": "TechMart",
            "subject": "Customer information and product guidance",
            "keywords": "TechMart, products, shipping, returns, warranty",
        })

        self.document.save(output_file)
        self.document.close()


def build_customer_guide():
    pdf = PDFBuilder()

    # Cover and introduction
    pdf.add_title("TechMart Customer Guide")

    pdf.add_paragraph(
        "A practical guide to TechMart products, "
        "orders, delivery, payments, returns, and warranty.",
        font_size=12,
        spacing=18,
    )

    pdf.add_paragraph(
        "Business: TechMart (Fictional E-commerce Store)"
    )

    pdf.add_paragraph("Version: 1.0")
    pdf.add_paragraph("Currency: Pakistani Rupees (PKR)")

    pdf.add_heading("1. About TechMart")

    pdf.add_paragraph(
        "TechMart is a fictional e-commerce electronics store "
        "created for a document-based Retrieval-Augmented "
        "Generation (RAG) project."
    )

    pdf.add_paragraph(
        "The sample catalog includes laptops and smartphones. "
        "Customers can use this guide to understand products, "
        "ordering procedures, and customer policies."
    )

    # Product catalog
    pdf.add_heading("2. Available Products")

    pdf.add_heading("TechMart ProBook 15")

    pdf.add_bullet("Product ID: LAP-001")
    pdf.add_bullet("Processor: Intel Core i5")
    pdf.add_bullet("RAM: 16GB")
    pdf.add_bullet("Storage: 512GB SSD")
    pdf.add_bullet("Display: 15.6 inch")
    pdf.add_bullet("Price: PKR 150,000")
    pdf.add_bullet("Available stock: 10 units")

    pdf.add_heading("TechMart UltraBook 14")

    pdf.add_bullet("Product ID: LAP-002")
    pdf.add_bullet("Processor: Intel Core i7")
    pdf.add_bullet("RAM: 16GB")
    pdf.add_bullet("Storage: 1TB SSD")
    pdf.add_bullet("Display: 14 inch")
    pdf.add_bullet("Price: PKR 185,000")
    pdf.add_bullet("Available stock: 5 units")

    pdf.add_heading("TechMart Smart X")

    pdf.add_bullet("Product ID: PHONE-001")
    pdf.add_bullet("RAM: 8GB")
    pdf.add_bullet("Storage: 256GB")
    pdf.add_bullet("Battery: 5000mAh")
    pdf.add_bullet("Display: 6.7 inch")
    pdf.add_bullet("Price: PKR 85,000")
    pdf.add_bullet("Available stock: 15 units")

    pdf.add_paragraph(
        "Product prices and stock must be verified against "
        "the current structured product catalog."
    )

    # Buying guidance
    pdf.add_heading("3. Product Selection Guidance")

    pdf.add_paragraph(
        "Laptop buyers should compare processor performance, "
        "RAM, SSD capacity, display size, portability, and "
        "graphics requirements."
    )

    pdf.add_paragraph(
        "For programming and professional multitasking, "
        "16GB RAM and SSD storage are practical starting points."
    )

    pdf.add_paragraph(
        "Gaming performance depends heavily on the dedicated "
        "GPU, cooling system, processor, and memory configuration. "
        "RAM alone does not establish gaming performance."
    )

    pdf.add_paragraph(
        "Smartphone buyers should compare processor, RAM, "
        "storage, battery capacity, display quality, and camera "
        "performance according to their usage."
    )

    # Shipping
    pdf.add_heading("4. Shipping and Delivery")

    pdf.add_bullet(
        "Major cities: 2-4 business days."
    )

    pdf.add_bullet(
        "Other serviceable cities: 4-7 business days."
    )

    pdf.add_bullet(
        "Remote areas: 5-10 business days."
    )

    pdf.add_bullet(
        "Standard shipping fee: PKR 250."
    )

    pdf.add_bullet(
        "Orders worth PKR 50,000 or more qualify for free "
        "standard shipping."
    )

    pdf.add_paragraph(
        "Orders are normally processed within 1 business day "
        "after confirmation. Delivery estimates exclude public "
        "holidays and may change due to courier disruptions."
    )

    pdf.add_paragraph(
        "Customers receive tracking information after dispatch. "
        "If tracking information is unavailable after 24 hours, "
        "customers should contact support."
    )

    # Returns
    pdf.add_heading("5. Returns and Refunds")

    pdf.add_bullet(
        "Return requests must be submitted within 7 calendar "
        "days after delivery."
    )

    pdf.add_bullet(
        "Eligible reasons include defective, damaged, incorrect, "
        "or incorrectly described products."
    )

    pdf.add_bullet(
        "Original packaging, accessories, and proof of purchase "
        "should be included."
    )

    pdf.add_paragraph(
        "Customers must obtain return authorization before "
        "shipping a product back."
    )

    pdf.add_paragraph(
        "Approved refunds are normally processed within "
        "5-7 business days after inspection and approval."
    )

    pdf.add_paragraph(
        "Refunds follow the original payment method or applicable "
        "verified bank transfer procedure."
    )

    # Warranty
    pdf.add_heading("6. Warranty Information")

    pdf.add_bullet(
        "Eligible laptops and smartphones have a limited "
        "12-month warranty."
    )

    pdf.add_bullet(
        "Warranty begins on the product delivery date."
    )

    pdf.add_bullet(
        "Coverage applies to eligible manufacturing defects "
        "and hardware failures under normal usage."
    )

    pdf.add_bullet(
        "Physical damage, liquid damage, unauthorized repairs, "
        "and misuse are excluded."
    )

    pdf.add_paragraph(
        "Warranty inspection normally takes 3-5 business days "
        "after the product reaches the authorized service facility. "
        "Repair or replacement time may vary."
    )

    # Payment
    pdf.add_heading("7. Payment Methods")

    pdf.add_bullet("Cash on Delivery (COD).")
    pdf.add_bullet("Debit cards and credit cards.")
    pdf.add_bullet("Bank transfers.")
    pdf.add_bullet("Supported mobile wallet payments.")

    pdf.add_paragraph(
        "All prices are displayed in PKR. The final payable "
        "amount, including applicable shipping charges, is "
        "displayed during checkout."
    )

    pdf.add_paragraph(
        "Customers must never share their card PIN, CVV, "
        "banking password, wallet PIN, or OTP with anyone."
    )

    # Support
    pdf.add_heading("8. Customer Support")

    pdf.add_paragraph(
        "For order, shipping, payment, return, or warranty "
        "questions, customers should contact TechMart support "
        "and provide their order ID and relevant product details."
    )

    # Important notice
    pdf.add_heading("9. Important Notice")

    pdf.add_paragraph(
        "This is a fictional sample customer guide created "
        "for the TechMart RAG project. It does not represent "
        "an actual company's commercial policies."
    )

    pdf.add_paragraph(
        "For detailed conditions, consult the individual "
        "shipping, return and refund, warranty, and payment "
        "policy documents included in the TechMart knowledge base."
    )

    pdf.save(OUTPUT_FILE)

    print("PDF created successfully.")
    print(f"Location: {OUTPUT_FILE}")


if __name__ == "__main__":
    build_customer_guide()
