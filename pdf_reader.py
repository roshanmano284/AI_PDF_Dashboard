import fitz


def extract_text(uploaded_file):
    """
    Extract text from a PDF using PyMuPDF only (No OCR).
    """

    pdf = fitz.open(
        stream=uploaded_file.read(),
        filetype="pdf"
    )

    total_pages = len(pdf)
    full_text = ""

    for page in pdf:
        text = page.get_text("text").strip()

        if text:
            full_text += text + "\n"

    pdf.close()

    return full_text, total_pages
    


