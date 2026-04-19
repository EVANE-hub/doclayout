import fitz
from PIL import Image


def pdf_to_images(pdf_path: str, dpi: int = 150) -> list[Image.Image]:
    """Convert each PDF page to a PIL Image."""
    doc = fitz.open(pdf_path)
    images: list[Image.Image] = []
    scale = dpi / 72
    mat = fitz.Matrix(scale, scale)
    for page in doc:
        pix = page.get_pixmap(matrix=mat, alpha=False)
        images.append(Image.frombytes("RGB", [pix.width, pix.height], pix.samples))
    doc.close()
    return images
