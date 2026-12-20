"""Compare rendered figure PDFs with reference PDFs by rasterising both (PyMuPDF).

Byte identity is not expected (PDF timestamps); the comparison is on the rendered pixels.
Reference PDFs are not part of the repository: pass the directory with ``--reference-dir``.
"""
import csv
from pathlib import Path

import numpy as np

DPI = 150


def _raster(path, dpi=DPI):
    import pymupdf
    with pymupdf.open(str(path)) as doc:
        page = doc[0]
        pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csRGB, alpha=False)
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3).copy()
        return arr, (float(page.rect.width), float(page.rect.height))


def compare_pdfs(a, b, dpi=DPI):
    """Return a dict of comparison statistics between two single-page PDFs."""
    ia, sa = _raster(a, dpi)
    ib, sb = _raster(b, dpi)
    res = {'size_a_pt': f'{sa[0]:.2f}x{sa[1]:.2f}', 'size_b_pt': f'{sb[0]:.2f}x{sb[1]:.2f}',
           'same_page_size': bool(np.allclose(sa, sb, atol=0.01)), 'same_pixel_shape': ia.shape == ib.shape}
    if ia.shape != ib.shape:
        res.update(max_abs_diff=None, mean_abs_diff=None, fraction_pixels_differing=None)
        return res, ia, ib
    d = np.abs(ia.astype(np.int16) - ib.astype(np.int16))
    res.update(max_abs_diff=int(d.max()), mean_abs_diff=float(d.mean()),
               fraction_pixels_differing=float((d.max(axis=2) > 0).mean()))
    return res, ia, ib


def side_by_side(ia, ib, path):
    """Write reference | rendered | difference (amplified) as one PNG."""
    from PIL import Image
    h = min(ia.shape[0], ib.shape[0])
    w = min(ia.shape[1], ib.shape[1])
    a, b = ia[:h, :w], ib[:h, :w]
    diff = 255 - np.minimum(255, 4 * np.abs(a.astype(np.int16) - b.astype(np.int16)).max(axis=2)).astype(np.uint8)
    diff = np.repeat(diff[:, :, None], 3, axis=2)
    gap = np.full((h, 10, 3), 128, np.uint8)
    Image.fromarray(np.concatenate([a, gap, b, gap, diff], axis=1)).save(path)


def run(out_dir, reference_dir, sidebyside_dir=None, names=None):
    """Compare ``<out_dir>/figures/<name>.pdf`` with ``<reference_dir>/<name>.pdf`` for every figure."""
    from .figures import REGISTRY
    out = Path(out_dir) / 'figures'
    ref = Path(reference_dir)
    rows = []
    for name in (names or list(REGISTRY)):
        mine, theirs = out / f'{name}.pdf', ref / f'{name}.pdf'
        if not mine.exists() or not theirs.exists():
            rows.append({'figure': name, 'status': 'MISSING ' + ('rendered' if not mine.exists() else 'reference')})
            print(f'{name}: ' + rows[-1]['status'])
            continue
        res, ia, ib = compare_pdfs(theirs, mine)
        res = {'figure': name, 'status': 'ok', **res}
        rows.append(res)
        print(f"{name}: same page size {res['same_page_size']}, max |diff| {res['max_abs_diff']}, "
              f"mean |diff| {res['mean_abs_diff']}, differing pixels {res['fraction_pixels_differing']}")
        if sidebyside_dir and (res['max_abs_diff'] != 0):
            Path(sidebyside_dir).mkdir(parents=True, exist_ok=True)
            side_by_side(ia, ib, Path(sidebyside_dir) / f'{name}.png')
    fields = list(dict.fromkeys(k for r in rows for k in r))
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'figcheck.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    return rows
