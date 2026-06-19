from __future__ import annotations

import re
import json
import subprocess
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pytesseract

easyocr = None


def _normalize_plate_text(text: str) -> str:
    text = text.upper().replace("-", " ").replace("_", " ")
    text = re.sub(r"[^A-Z0-9 ]+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def is_probable_turkish_plate(text: str | None) -> bool:
    if not text:
        return False
    normalized = _normalize_plate_text(text)
    return bool(re.match(r"^[0-9]{2}\s?[A-Z]{1,3}\s?[0-9]{2,4}$", normalized))


@dataclass(slots=True)
class OcrResult:
    text: str | None
    confidence: float | None
    readability: float | None


class TurkishPlateRecognizer:
    def __init__(self, config: dict):
        self.patterns = [re.compile(item) for item in config.get("regex_patterns", [])]
        self.psm_values = config.get("tesseract_psm", [7])
        self.whitelist = config.get("whitelist", "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 ")
        self._easy_reader = None
        self.vision_script = Path(__file__).resolve().parents[2] / "scripts" / "vision_ocr.swift"

    def _readability(self, plate_crop: np.ndarray) -> float:
        gray = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)
        lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        bright = float(np.mean(gray)) / 255.0
        return float(max(0.0, min(1.0, 0.65 * min(lap_var / 180.0, 1.0) + 0.35 * bright)))

    def _variants(self, plate_crop: np.ndarray) -> list[np.ndarray]:
        gray = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
        blur = cv2.GaussianBlur(gray, (3, 3), 0)
        _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        adaptive = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 7)
        inverted = 255 - thresh
        return [gray, thresh, adaptive, inverted]

    def _score(self, text: str) -> float:
        compact = text.replace(" ", "")
        if not compact:
            return 0.0
        score = min(len(compact) / 8.0, 1.0) * 0.4
        if any(pattern.match(text) for pattern in self.patterns):
            score += 0.6
        return min(score, 1.0)

    def is_valid(self, text: str | None) -> bool:
        if not text:
            return False
        return any(pattern.match(text) for pattern in self.patterns)

    def _easyocr_result(self, plate_crop: np.ndarray) -> tuple[str | None, float | None]:
        if easyocr is None:
            return None, None
        if self._easy_reader is None:
            self._easy_reader = easyocr.Reader(["en"], gpu=False, verbose=False)
        results = self._easy_reader.readtext(plate_crop, detail=1, paragraph=False, allowlist=self.whitelist)
        best_text = None
        best_conf = None
        for _, text, conf in results:
            normalized = _normalize_plate_text(text)
            score = self._score(normalized)
            if not normalized:
                continue
            final_conf = min(1.0, float(conf) * 0.6 + score * 0.4)
            if best_conf is None or final_conf > best_conf:
                best_text = normalized
                best_conf = final_conf
        return best_text, best_conf

    def _vision_result(self, plate_crop: np.ndarray) -> tuple[str | None, float | None]:
        if not self.vision_script.exists():
            return None, None
        with tempfile.NamedTemporaryFile(suffix=".png", delete=True) as temp_file:
            cv2.imwrite(temp_file.name, plate_crop)
            proc = subprocess.run(
                ["swift", str(self.vision_script), temp_file.name],
                check=False,
                capture_output=True,
                text=True,
            )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None, None
        try:
            payload = json.loads(proc.stdout)
        except json.JSONDecodeError:
            return None, None
        best_text = None
        best_conf = None
        for item in payload:
            normalized = _normalize_plate_text(item.get("text", ""))
            if not normalized:
                continue
            base_conf = float(item.get("confidence", 0.0))
            score = self._score(normalized)
            final_conf = min(1.0, base_conf * 0.55 + score * 0.45)
            if best_conf is None or final_conf > best_conf:
                best_text = normalized
                best_conf = final_conf
        return best_text, best_conf

    def recognize(self, plate_crop: np.ndarray | None) -> OcrResult:
        if plate_crop is None or plate_crop.size == 0:
            return OcrResult(text=None, confidence=None, readability=None)

        readability = self._readability(plate_crop)
        candidates: list[tuple[str, float]] = []
        config_base = f"-c tessedit_char_whitelist={self.whitelist}"
        for variant in self._variants(plate_crop):
            for psm in self.psm_values:
                text = pytesseract.image_to_string(variant, config=f"{config_base} --psm {psm} --oem 1")
                normalized = _normalize_plate_text(text)
                if normalized:
                    candidates.append((normalized, self._score(normalized)))

        if not candidates:
            vision_text, vision_conf = self._vision_result(plate_crop)
            if vision_text:
                return OcrResult(text=vision_text, confidence=vision_conf or 0.0, readability=readability)
            easy_text, easy_conf = self._easyocr_result(plate_crop)
            return OcrResult(text=easy_text, confidence=easy_conf or 0.0, readability=readability)

        best_text, _ = max(candidates, key=lambda item: item[1])
        votes = Counter(item[0] for item in candidates)
        confidence = min(1.0, (votes[best_text] / max(len(candidates), 1)) * 0.35 + self._score(best_text) * 0.65)
        if confidence < 0.65 or not any(pattern.match(best_text) for pattern in self.patterns):
            vision_text, vision_conf = self._vision_result(plate_crop)
            if vision_text and (vision_conf or 0.0) > confidence:
                best_text, confidence = vision_text, vision_conf or confidence
            easy_text, easy_conf = self._easyocr_result(plate_crop)
            if easy_text and (easy_conf or 0.0) > confidence:
                best_text, confidence = easy_text, easy_conf or confidence
        return OcrResult(text=best_text, confidence=confidence, readability=readability)


def aggregate_plate_votes(candidates: list[tuple[str, float]]) -> tuple[str | None, float | None]:
    if not candidates:
        return None, None
    valid_candidates = [(text, confidence) for text, confidence in candidates if is_probable_turkish_plate(text)]
    if valid_candidates:
        candidates = valid_candidates
    weighted: dict[str, float] = {}
    for text, confidence in candidates:
        bonus = 0.25 if is_probable_turkish_plate(text) else 0.0
        weighted[text] = weighted.get(text, 0.0) + confidence + bonus
    best_text = max(weighted, key=weighted.get)
    total = sum(weighted.values()) or 1.0
    return best_text, weighted[best_text] / total
