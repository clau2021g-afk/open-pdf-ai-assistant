import pytest

from pdfai.pdf_loader import extract_pages, load_pdf_text


def test_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        extract_pages("this_file_does_not_exist.pdf")


def test_extract_pages_on_real_pdf(tmp_path):
    pypdf = pytest.importorskip("pypdf")
    from pypdf import PdfWriter

    pdf_path = tmp_path / "sample.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    writer.add_blank_page(width=200, height=200)
    with open(pdf_path, "wb") as f:
        writer.write(f)

    pages = extract_pages(pdf_path)
    assert len(pages) == 2
    assert pages[0].number == 1
    assert pages[1].number == 2
    # Blank pages have no extractable text, but extraction must not raise.
    assert pages[0].text == ""


def test_load_pdf_text_joins_pages_with_form_feed(tmp_path):
    from pypdf import PdfWriter

    pdf_path = tmp_path / "sample.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    writer.add_blank_page(width=200, height=200)
    with open(pdf_path, "wb") as f:
        writer.write(f)

    text = load_pdf_text(pdf_path)
    assert "\f" in text
