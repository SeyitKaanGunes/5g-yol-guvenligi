"""iPhone .MOV dosyalarindan lens metadata'sini cikarir ve focal_px hesaplar.

Apple, QuickTime moov/meta atomlarina `com.apple.quicktime.camera.focal_length.35mm_equivalent`
anahtarini yazar. 35mm-esdegerlik video karesinin DIYAGONALI uzerinden kurulur:
  f_px = (diag_px / 2) / tan( atan(21.63mm / f35) )   (full-frame diyagonal 43.27mm)
Cikan focal_px, plaka-metrik hizin dogru mutlak olcege cekilmesi icin kullanilir
(hiz focal ile lineer olcekenir: hiz_dogru = hiz_raporlanan * f_dogru / f_kullanilan).
"""

from __future__ import annotations

import struct
import sys
from math import atan, tan
from pathlib import Path

import cv2

FULL_FRAME_HALF_DIAG_MM = 21.63  # sqrt(36^2+24^2)/2


def iter_atoms(data: bytes, start: int, end: int):
    offset = start
    while offset + 8 <= end:
        size = struct.unpack(">I", data[offset:offset + 4])[0]
        atom_type = data[offset + 4:offset + 8]
        header = 8
        if size == 1:
            size = struct.unpack(">Q", data[offset + 8:offset + 16])[0]
            header = 16
        elif size == 0:
            size = end - offset
        if size < header:
            return
        yield atom_type, offset + header, min(offset + size, end)
        offset += size


def parse_meta(data: bytes, start: int, end: int) -> dict[str, str]:
    """moov/meta icindeki keys+ilst ciftini cozer (QT ve ISO varyantlari)."""
    for probe_start in (start, start + 4):  # ISO meta'da 4 bayt version/flags olur
        keys: list[str] = []
        values: dict[int, bytes] = {}
        for atom_type, a_start, a_end in iter_atoms(data, probe_start, end):
            if atom_type == b"keys":
                count = struct.unpack(">I", data[a_start + 4:a_start + 8])[0]
                pos = a_start + 8
                for _ in range(count):
                    key_size = struct.unpack(">I", data[pos:pos + 4])[0]
                    keys.append(data[pos + 8:pos + key_size].decode("utf-8", "replace"))
                    pos += key_size
            elif atom_type == b"ilst":
                for entry_type, e_start, e_end in iter_atoms(data, a_start, a_end):
                    index = struct.unpack(">I", entry_type)[0]
                    for d_type, d_start, d_end in iter_atoms(data, e_start, e_end):
                        if d_type == b"data":
                            values[index] = data[d_start + 8:d_end]
        if keys and values:
            return {keys[i - 1]: v.decode("utf-8", "replace") for i, v in values.items() if 1 <= i <= len(keys)}
    return {}


def extract_metadata(path: Path) -> dict[str, str]:
    data = path.read_bytes()
    for atom_type, start, end in iter_atoms(data, 0, len(data)):
        if atom_type == b"moov":
            for sub_type, s_start, s_end in iter_atoms(data, start, end):
                if sub_type == b"meta":
                    meta = parse_meta(data, s_start, s_end)
                    if meta:
                        return meta
    return {}


def main() -> None:
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "test_verisi_5g")
    print(f"{'video':16s} {'lens/f35':28s} {'WxH':12s} {'f_px(gercek)':>12s} {'f_px(kullanilan)':>16s} {'hiz carpani':>11s}")
    for path in sorted(folder.glob("*.MOV")):
        meta = extract_metadata(path)
        f35_raw = meta.get("com.apple.quicktime.camera.focal_length.35mm_equivalent")
        model = meta.get("com.apple.quicktime.model", "?")
        cap = cv2.VideoCapture(str(path))
        ok, frame = cap.read()
        cap.release()
        if not ok:
            print(f"{path.name}: okunamadi")
            continue
        height, width = frame.shape[:2]
        if not f35_raw:
            print(f"{path.name:16s} f35 metadata yok ({model})")
            continue
        f35 = float(f35_raw)
        half_diag_px = (width ** 2 + height ** 2) ** 0.5 / 2.0
        f_px_true = half_diag_px / tan(atan(FULL_FRAME_HALF_DIAG_MM / f35))
        f_px_used = 3263.32 * (width / 3840.0)  # estimator'in frame-width rescale kurali
        factor = f_px_true / f_px_used
        print(f"{path.name:16s} {model[:20]:20s} f35={f35:<4.0f} {width}x{height:<6d} {f_px_true:12.0f} {f_px_used:16.0f} {factor:11.2f}")


if __name__ == "__main__":
    main()
