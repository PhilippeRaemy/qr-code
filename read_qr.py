import argparse
import os
import re
import io
import fitz  # PyMuPDF
from PIL import Image, ImageOps, ImageEnhance


def preprocess_and_decode(pil_img) -> str:
    """
    Enhances, thresholds, and upscales a scanner image to make it readable for pyzbar.
    """
    from pyzbar.pyzbar import decode

    # 1. Attempt decoding completely raw first
    decoded_objects = decode(pil_img)
    if decoded_objects:
        return decoded_objects[0].data.decode("utf-8")

    # 2. Pre-processing: Convert to Grayscale
    gray_img = ImageOps.grayscale(pil_img)

    # Upscale the image x2 using a high-quality filter (helps with tiny/compressed scanned pixels)
    w, h = gray_img.size
    scaled_img = gray_img.resize((w * 2, h * 2), Image.Resampling.LANCZOS)

    # Boost contrast sharply to clear compression artifacts
    enhancer = ImageEnhance.Contrast(scaled_img)
    high_contrast = enhancer.enhance(3.0)

    # Convert to pure black and white via adaptive point thresholding
    binary_img = high_contrast.point(lambda x: 0 if x < 140 else 255, '1')

    # Try decoding the hardened black-and-white copy
    decoded_objects = decode(binary_img)
    if decoded_objects:
        return decoded_objects[0].data.decode("utf-8")

    return None


def extract_invoice_data(pdf_path: str) -> dict:
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"The file '{pdf_path}' does not exist.")

    doc = fitz.open(pdf_path)
    qr_data_raw = None
    full_text = ""

    for page_num in range(len(doc)):
        page = doc[page_num]
        full_text += page.get_text() + "\n"

        if qr_data_raw:
            continue

        # --- APPROACH A: High-DPI Page Render with Enhancements ---
        pix = page.get_pixmap(matrix=fitz.Matrix(3, 3))  # Crisp 3x Zoom
        rendered_image = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)

        qr_data_raw = preprocess_and_decode(rendered_image)

        # --- APPROACH B: Raw Object Stream Extraction (Fallback) ---
        if not qr_data_raw:
            image_list = page.get_images()
            for img_info in image_list:
                xref = img_info[0]
                try:
                    base_image = doc.extract_image(xref)
                    image_bytes = base_image["image"]
                    raw_extracted_img = Image.open(io.BytesIO(image_bytes))

                    qr_data_raw = preprocess_and_decode(raw_extracted_img)
                    if qr_data_raw:
                        break
                except Exception:
                    continue

    parsed_qr = {}
    if qr_data_raw and qr_data_raw.startswith("SPC"):
        lines = qr_data_raw.splitlines()
        get_line = lambda idx: lines[idx].strip() if idx < len(lines) else ""
        parsed_qr = {
            "Creditor_Name": get_line(5),
            "Amount"       : float(get_line(18)) if get_line(18) else None,
            "Currency"     : get_line(19),
            "Reference"    : get_line(28),
        }
    else:
        raise ValueError("Could not detect or read a valid Swiss QR code from the document.")

    # Date processing
    date_pattern = r'\b(0[1-9]|[12]\d|3[01])\.(0[1-9]|1[0-2])\.([12]\d{3})\b'
    dates_found = re.findall(date_pattern, full_text)
    invoice_date = ".".join(dates_found[0]) if dates_found else None

    return {
        "qr_details"    : parsed_qr,
        "extracted_date": invoice_date
    }


def main():
    parser = argparse.ArgumentParser(description="Enhanced Scanner-Resilient Swiss QR Invoice Parser.")
    parser.add_argument("pdf_file", help="Path to the PDF invoice file.")
    parser.add_argument("-v", "--verbose", action="store_true", help="Print detailed dictionary structures.")

    args = parser.parse_args()

    try:
        result = extract_invoice_data(args.pdf_file)
        if args.verbose:
            import pprint
            pprint.pprint(result)
        else:
            qr = result["qr_details"]
            print(f"File:      {os.path.basename(args.pdf_file)}")
            print(f"Date:      {result['extracted_date'] or 'Not Found'}")
            print(f"Creditor:  {qr.get('Creditor_Name', 'Not Found')}")
            print(f"Amount:    {qr.get('Amount', 'N/A')} {qr.get('Currency', '')}")
            print(f"Reference: {qr.get('Reference', 'N/A')}")
    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    main()