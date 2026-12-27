"""Decode images in bounded batches and index their SigLIP 2 embeddings."""

import sys

from PIL import Image, ImageOps

from .papers import scan_files
from .store import fingerprint

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".gif"}


def index_images(directory, index, encoder, batch_size):
    pending = []
    indexed = skipped = failed = 0
    for path in scan_files(directory, IMAGE_EXTENSIONS):
        try:
            stamp = fingerprint(path)
            if index.unchanged(path, stamp) is not None:
                skipped += 1
            else:
                pending.append((path, stamp))
        except OSError as exc:
            print(f"失败 {path} · {exc}", file=sys.stderr)
            failed += 1
    for start in range(0, len(pending), batch_size):
        entries = []
        decoded = []
        for path, stamp in pending[start:start + batch_size]:
            try:
                with Image.open(path) as original:
                    decoded.append(ImageOps.exif_transpose(original).convert("RGB"))
                entries.append((path, stamp))
            except (OSError, ValueError, Image.DecompressionBombError) as exc:
                print(f"失败 {path} · {exc}", file=sys.stderr)
                failed += 1
        if not entries:
            continue
        try:
            vectors = encoder.images(decoded)
        finally:
            for image in decoded:
                image.close()
        for (path, stamp), vector in zip(entries, vectors):
            try:
                index.save(path, stamp, vector[None, :])
            except (OSError, ValueError) as exc:
                print(f"失败 {path} · {exc}", file=sys.stderr)
                failed += 1
            else:
                indexed += 1
    print(f"图片索引完成 · 已索引 {indexed} · 跳过 {skipped} · 失败 {failed}")
    return int(failed > 0)
