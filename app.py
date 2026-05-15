# app.py  –  Image & PDF → text (Tesseract OCR + column-aware glossary parser)

from flask import Flask, render_template, request, redirect
from werkzeug.utils import secure_filename
from pdf2image import convert_from_path
from PIL import Image
import pytesseract
from pytesseract import Output          # ← NEW
import pandas as pd                     # ← NEW
import os

# ────────────────────────────
# Flask & misc. config
# ────────────────────────────
app = Flask(__name__)

app.config['UPLOAD_FOLDER']      = 'uploads'
app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg', 'tiff', 'bmp', 'pdf'}
app.config['MAX_CONTENT_LENGTH'] = 32 * 1024 * 1024        # 32 MB

pytesseract.pytesseract.tesseract_cmd = (
    r'C:\Program Files\Tesseract-OCR\tesseract.exe'        # ← adjust
)
POPPLER_PATH = (
    r'C:\Projects\Image to Text\poppler-24.08.0\Library\bin'
)

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# ────────────────────────────
# Helpers
# ────────────────────────────
def allowed_file(filename: str) -> bool:
    return (
        '.' in filename
        and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']
    )

def ocr_image(img: Image.Image, lang_str: str) -> str:
    """Plain OCR for single images (non-glossary pages)."""
    return pytesseract.image_to_string(img, lang=lang_str)

# ─── NEW: column-aware extractor for IYT glossary pages ──────────────────
def glossary_pairs(img: Image.Image, lang='eng'):
    """
    Return a list of (term, definition) tuples detected on one page
    with a two-column ‘term | definition’ layout.
    """
    data = pytesseract.image_to_data(
        img, lang=lang, config='--psm 4', output_type=Output.DICT
    )

    df = (
        pd.DataFrame(data)
          .loc[lambda d: (d.conf.astype(int) > 40) & (d.text.str.strip() != '')]
          .assign(right=lambda d: d.left + d.width)
    )

    # build complete logical lines
    lines = (
        df.groupby(['block_num', 'par_num', 'line_num'])
          .apply(lambda g: pd.Series({
              'x0': g.left.min(),
              'text': ' '.join(g.sort_values('left').text)
          }))
          .reset_index(drop=True)
          .sort_values('x0')
          .to_dict('records')
    )

    # find the split between the two columns
    col_split = sorted(l['x0'] for l in lines)[len(lines)//2] + 20

    # rebuild term/definition pairs
    pairs, current_term = [], None
    for line in sorted(lines, key=lambda l: l['x0']):
        if line['x0'] < col_split:
            if current_term:                     # previous term had no definition
                pairs.append((current_term, ''))
            current_term = line['text']
        else:
            if current_term:
                pairs.append((current_term, line['text']))
                current_term = None
            elif pairs:
                # continuation of a wrapped definition
                term, desc = pairs[-1]
                pairs[-1] = (term, f"{desc} {line['text']}")

    if current_term:                             # last dangling term
        pairs.append((current_term, ''))

    return pairs

def ocr_pdf(pdf_path: str, lang_str: str) -> str:
    """OCR every page; use column parser when appropriate."""
    pages = convert_from_path(pdf_path, dpi=300, poppler_path=POPPLER_PATH)
    text_parts = []
    for i, page in enumerate(pages, start=1):
        pairs = glossary_pairs(page, lang_str)
        if pairs and len(pairs) > 3:             # looks like a glossary page
            pretty = '\n'.join(f"{t}\t{d}" for t, d in pairs)
        else:                                    # fall back to simple OCR
            pretty = ocr_image(page, lang_str)
        text_parts.append(f"\n\n--- Page {i} ---\n{pretty}")
    return ''.join(text_parts)

# ────────────────────────────
# Routes
# ────────────────────────────
@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        uploaded = request.files.get('file')
        if not uploaded or uploaded.filename == '' or not allowed_file(uploaded.filename):
            return redirect(request.url)

        filename = secure_filename(uploaded.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        uploaded.save(filepath)

        selected = request.form.getlist('languages') or ['eng']
        lang_str = '+'.join(selected)

        try:
            if filename.lower().endswith('.pdf'):
                extracted_text = ocr_pdf(filepath, lang_str)
            else:
                img = Image.open(filepath)
                extracted_text = ocr_image(img, lang_str)
        except Exception as e:
            extracted_text = f"Error during OCR: {e}"

        # optional: os.remove(filepath)
        return render_template('result.html', text=extracted_text)

    return render_template('index.html')

# ────────────────────────────
# Main
# ────────────────────────────
if __name__ == '__main__':
    app.run(debug=True)
