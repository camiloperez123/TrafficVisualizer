#!/usr/bin/env python3
"""
Quick utility to recursively collect PDFs from a root folder,
insert a clear separator page for each file, merge into one PDF,
and try to compress the result to be under a given max size using Ghostscript.

Usage:
    python scripts/merge_pdfs.py --root "C:\\Users\\marks\\OneDrive\\Documentos\\ProgramasEstudio" --output merged.pdf --max-mb 10

Requirements:
    - Python packages: pypdf, reportlab
    - Ghostscript (optional but recommended for compression). On Windows the executable is usually `gswin64c` or `gswin32c`.

The script will try several Ghostscript quality presets if the initial merged file exceeds the size limit.
"""
import argparse
import io
import os
import shutil
import subprocess
import sys
import tempfile

from pypdf import PdfReader, PdfWriter
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas


def find_pdfs(root_path):
    pdfs = []
    for dirpath, dirnames, filenames in os.walk(root_path):
        for fn in filenames:
            if fn.lower().endswith('.pdf'):
                pdfs.append(os.path.join(dirpath, fn))
    pdfs.sort()
    return pdfs


def make_separator_pdf(title_text, pagesize=A4):
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=pagesize)
    width, height = pagesize
    c.setFont('Helvetica-Bold', 16)
    # Title centered
    c.drawCentredString(width / 2, height - 120, "--- Archivo ---")
    c.setFont('Helvetica', 12)
    # Wrap a long path if needed
    max_width = width - 80
    lines = []
    # simple wrap
    words = title_text.split()
    cur = ""
    for w in words:
        test = (cur + " " + w).strip()
        if c.stringWidth(test, 'Helvetica', 12) <= max_width:
            cur = test
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)

    y = height - 160
    for line in lines:
        c.drawCentredString(width / 2, y, line)
        y -= 18

    c.showPage()
    c.save()
    buf.seek(0)
    return buf


def merge_with_separators(pdf_paths, output_path):
    writer = PdfWriter()
    for p in pdf_paths:
        sep = make_separator_pdf(p)
        reader_sep = PdfReader(sep)
        for page in reader_sep.pages:
            writer.add_page(page)
        reader_pdf = PdfReader(p)
        for page in reader_pdf.pages:
            writer.add_page(page)
    with open(output_path, 'wb') as f:
        writer.write(f)


def find_ghostscript_executable():
    # Try common names
    names = ['gs', 'gswin64c', 'gswin32c']
    for n in names:
        path = shutil.which(n)
        if path:
            return path
    return None


def compress_with_ghostscript(input_pdf, output_pdf, preset):
    gs = find_ghostscript_executable()
    if not gs:
        raise FileNotFoundError('Ghostscript executable not found on PATH')
    # preset: one of /prepress, /printer, /ebook, /screen
    cmd = [
        gs,
        '-dNOPAUSE',
        '-dBATCH',
        '-dQUIET',
        '-sDEVICE=pdfwrite',
        '-dCompatibilityLevel=1.4',
        f'-dPDFSETTINGS={preset}',
        '-dDetectDuplicateImages=true',
        '-dCompressFonts=true',
        f'-sOutputFile={output_pdf}',
        input_pdf,
    ]
    subprocess.run(cmd, check=True)


def ensure_under_size(initial_pdf, desired_path, max_bytes):
    # Try progressive Ghostscript presets from higher to lower quality
    presets = ['/prepress', '/printer', '/ebook', '/screen']
    current = initial_pdf
    size = os.path.getsize(current)
    if size <= max_bytes:
        shutil.move(current, desired_path)
        return True, os.path.getsize(desired_path)

    gs = find_ghostscript_executable()
    if not gs:
        # Can't compress; just move and report failure
        shutil.move(current, desired_path)
        return False, size

    # Try presets
    for p in presets:
        with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmpf:
            tmpname = tmpf.name
        try:
            compress_with_ghostscript(current, tmpname, p)
            new_size = os.path.getsize(tmpname)
            if new_size <= max_bytes:
                shutil.move(tmpname, desired_path)
                return True, new_size
            # otherwise accept and continue trying next preset
            current = tmpname
        except subprocess.CalledProcessError:
            # try next
            if os.path.exists(tmpname):
                os.remove(tmpname)
            continue

    # Final try with aggressive downsampling
    with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmpf:
        tmpname2 = tmpf.name
    gs_cmd = [
        gs,
        '-dNOPAUSE',
        '-dBATCH',
        '-dQUIET',
        '-sDEVICE=pdfwrite',
        '-dCompatibilityLevel=1.4',
        '-dPDFSETTINGS=/screen',
        '-dDownsampleColorImages=true',
        '-dColorImageResolution=72',
        '-dDownsampleGrayImages=true',
        '-dGrayImageResolution=72',
        '-dDownsampleMonoImages=true',
        '-dMonoImageResolution=72',
        f'-sOutputFile={tmpname2}',
        current,
    ]
    try:
        subprocess.run(gs_cmd, check=True)
        final_size = os.path.getsize(tmpname2)
        if final_size <= max_bytes:
            shutil.move(tmpname2, desired_path)
            return True, final_size
        else:
            shutil.move(tmpname2, desired_path)
            return False, final_size
    except subprocess.CalledProcessError:
        if os.path.exists(tmpname2):
            os.remove(tmpname2)
        # move the last current to desired path
        shutil.move(current, desired_path)
        return False, os.path.getsize(desired_path)


def human_size(n):
    for unit in ['B', 'KB', 'MB', 'GB']:
        if n < 1024.0:
            return f"{n:.2f}{unit}"
        n /= 1024.0
    return f"{n:.2f}TB"


def main():
    parser = argparse.ArgumentParser(description='Merge PDFs recursively with separators and try to keep under size limit')
    parser.add_argument('--root', required=False, default=r"C:\\Users\\marks\\OneDrive\\Documentos\\ProgramasEstudio", help='Root folder to search for PDFs')
    parser.add_argument('--output', required=False, default='merged.pdf', help='Final output path')
    parser.add_argument('--max-mb', type=float, default=10.0, help='Maximum desired size in MB')
    args = parser.parse_args()

    root = args.root
    out = args.output
    max_bytes = int(args.max_mb * 1024 * 1024)

    if not os.path.exists(root):
        print(f'Root path does not exist: {root}', file=sys.stderr)
        sys.exit(2)

    pdfs = find_pdfs(root)
    if not pdfs:
        print('No PDF files found under root.', file=sys.stderr)
        sys.exit(1)

    print(f'Found {len(pdfs)} PDF files. Merging...')

    with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmpf:
        interim = tmpf.name

    try:
        merge_with_separators(pdfs, interim)
        initial_size = os.path.getsize(interim)
        print('Initial merged size:', human_size(initial_size))

        ok, final_size = ensure_under_size(interim, out, max_bytes)
        if ok:
            print(f'Success: final file {out} is {human_size(final_size)} (<= {args.max_mb}MB)')
            sys.exit(0)
        else:
            print(f'Warning: final file {out} is {human_size(final_size)} (exceeds {args.max_mb}MB)')
            print('Try removing large PDFs or install better compression tools.')
            sys.exit(3)
    finally:
        # cleanup if interim still exists
        if os.path.exists(interim):
            try:
                os.remove(interim)
            except Exception:
                pass


if __name__ == '__main__':
    main()
