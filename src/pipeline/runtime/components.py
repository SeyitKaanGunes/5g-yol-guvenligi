"""Model wrappers for canonical local runtime."""

from __future__ import annotations

import argparse
import base64
import io
import json
import subprocess
import tempfile
import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import requests
from PIL import Image

from pipeline.env import create_onnxruntime_cuda_session
from pipeline.env import probe_onnxruntime_cuda_session
from pipeline.exceptions import DependencyMissingError, ModelArtifactError
from pipeline.models import build_tsm_model
from pipeline.schemas import BoundingBox


@dataclass(slots=True)
class DetectionResult:
    vehicle_bbox: BoundingBox
    vehicle_conf: float
    plate_bbox: BoundingBox | None = None
    plate_conf: float | None = None


@dataclass(slots=True)
class OCRResult:
    text: str | None
    confidence: float | None
    bbox: BoundingBox | None = None


@dataclass(slots=True)
class BehaviorResult:
    label: str
    confidence: float


@dataclass(slots=True)
class ObjectDetectionResult:
    label: str
    confidence: float
    bbox: BoundingBox


@dataclass(slots=True)
class FaceAnchorResult:
    bbox: BoundingBox
    confidence: float


@dataclass(slots=True)
class FaceOrientationResult:
    pitch: float
    yaw: float
    roll: float


def _resolve_torch_device():
    try:
        import torch
    except ModuleNotFoundError:
        return None, "cpu"
    if torch.cuda.is_available():
        return torch.device("cuda"), "cuda:0"
    return torch.device("cpu"), "cpu"


def _expand_bbox(bbox: BoundingBox, frame_shape: tuple[int, int, int] | tuple[int, int], expand_ratio: float) -> BoundingBox:
    width = bbox.x_max - bbox.x_min
    height = bbox.y_max - bbox.y_min
    expand_x = int(width * expand_ratio)
    expand_y = int(height * expand_ratio)
    max_width = int(frame_shape[1])
    max_height = int(frame_shape[0])
    return BoundingBox(
        x_min=max(0, bbox.x_min - expand_x),
        y_min=max(0, bbox.y_min - expand_y),
        x_max=min(max_width, bbox.x_max + expand_x),
        y_max=min(max_height, bbox.y_max + expand_y),
    )


class YoloDetectorModel:
    def __init__(
        self,
        model_path: str | Path,
        score_threshold: float,
        *,
        class_names: set[str] | None = None,
        image_size: int = 1280,
    ) -> None:
        try:
            from ultralytics import YOLO
        except ModuleNotFoundError as exc:
            msg = "ultralytics bagimliligi eksik."
            raise DependencyMissingError(msg) from exc
        _device, device_name = _resolve_torch_device()
        self.device_name = device_name
        self.score_threshold = score_threshold
        self.class_names = {name.lower() for name in class_names} if class_names is not None else None
        self.image_size = image_size
        self.model = YOLO(str(model_path))

    def predict(self, frame) -> list[ObjectDetectionResult]:  # noqa: ANN001
        prediction = self.model.predict(
            source=frame,
            conf=self.score_threshold,
            imgsz=self.image_size,
            device=self.device_name,
            verbose=False,
        )[0]
        names = prediction.names
        detections: list[ObjectDetectionResult] = []
        if prediction.boxes is None:
            return detections
        for box in prediction.boxes:
            confidence = float(box.conf.item())
            if confidence < self.score_threshold:
                continue
            cls_index = int(box.cls.item())
            label = str(names.get(cls_index, cls_index)).lower()
            if self.class_names is not None and label not in self.class_names:
                continue
            x_min, y_min, x_max, y_max = map(int, box.xyxy[0].tolist())
            if x_max <= x_min or y_max <= y_min:
                continue
            detections.append(
                ObjectDetectionResult(
                    label=label,
                    confidence=confidence,
                    bbox=BoundingBox(x_min=x_min, y_min=y_min, x_max=x_max, y_max=y_max),
                )
            )
        return detections


class DetectorModel:
    def __init__(
        self,
        model_path: str | Path,
        score_threshold: float,
        class_names: list[str],
        image_size: int = 1280,
    ) -> None:
        self.model = YoloDetectorModel(
            model_path,
            score_threshold,
            class_names=set(class_names),
            image_size=image_size,
        )

    def predict(self, frame) -> list[DetectionResult]:  # noqa: ANN001
        detections = self.model.predict(frame)
        return [
            DetectionResult(vehicle_bbox=detection.bbox, vehicle_conf=detection.confidence)
            for detection in detections
        ]


class PlateDetectorModel:
    def __init__(
        self,
        model_path: str | Path,
        score_threshold: float,
        *,
        image_size: int = 960,
    ) -> None:
        if not Path(model_path).exists():
            msg = f"Plate detector modeli bulunamadi: {model_path}"
            raise ModelArtifactError(msg)
        self.model = YoloDetectorModel(model_path, score_threshold, class_names=None, image_size=image_size)

    def predict_vehicle(self, frame, vehicle_bbox: BoundingBox) -> ObjectDetectionResult | None:  # noqa: ANN001
        crop = frame[vehicle_bbox.y_min:vehicle_bbox.y_max, vehicle_bbox.x_min:vehicle_bbox.x_max]
        if crop.size == 0:
            return None
        detections = self.model.predict(crop)
        if not detections:
            return None
        crop_height, crop_width = crop.shape[:2]
        best_detection = None
        best_score = -1.0
        for detection in detections:
            bbox = detection.bbox
            width_ratio = (bbox.x_max - bbox.x_min) / max(1.0, float(crop_width))
            height_ratio = (bbox.y_max - bbox.y_min) / max(1.0, float(crop_height))
            aspect_ratio = (bbox.x_max - bbox.x_min) / max(1.0, float(bbox.y_max - bbox.y_min))
            if width_ratio < 0.08 or height_ratio < 0.03:
                continue
            geometry_score = min(1.0, max(0.0, (aspect_ratio - 1.2) / 4.0))
            lower_bias = bbox.y_max / max(1.0, float(crop_height))
            score = detection.confidence + (0.15 * geometry_score) + (0.1 * lower_bias)
            if score > best_score:
                best_score = score
                best_detection = detection
        if best_detection is None:
            return None
        absolute_bbox = BoundingBox(
            x_min=vehicle_bbox.x_min + best_detection.bbox.x_min,
            y_min=vehicle_bbox.y_min + best_detection.bbox.y_min,
            x_max=vehicle_bbox.x_min + best_detection.bbox.x_max,
            y_max=vehicle_bbox.y_min + best_detection.bbox.y_max,
        )
        return ObjectDetectionResult(
            label="license_plate",
            confidence=best_detection.confidence,
            bbox=absolute_bbox,
        )


class PhoneDetectorModel:
    def __init__(
        self,
        model_path: str | Path,
        score_threshold: float,
        *,
        image_size: int = 960,
        class_name: str = "cell phone",
    ) -> None:
        self.model = YoloDetectorModel(
            model_path,
            score_threshold,
            class_names={class_name},
            image_size=image_size,
        )

    def predict_roi(self, frame, roi_bbox: BoundingBox | None) -> list[ObjectDetectionResult]:  # noqa: ANN001
        if roi_bbox is None:
            return []
        crop = frame[roi_bbox.y_min:roi_bbox.y_max, roi_bbox.x_min:roi_bbox.x_max]
        if crop.size == 0:
            return []
        detections = self.model.predict(crop)
        results: list[ObjectDetectionResult] = []
        for detection in detections:
            absolute_bbox = BoundingBox(
                x_min=roi_bbox.x_min + detection.bbox.x_min,
                y_min=roi_bbox.y_min + detection.bbox.y_min,
                x_max=roi_bbox.x_min + detection.bbox.x_max,
                y_max=roi_bbox.y_min + detection.bbox.y_max,
            )
            results.append(
                ObjectDetectionResult(
                    label=detection.label,
                    confidence=detection.confidence,
                    bbox=absolute_bbox,
                )
            )
        return results


class YoloWorldCabinObjectModel:
    def __init__(
        self,
        model_path: str | Path,
        prompts: list[str],
        score_threshold: float,
        *,
        image_size: int = 960,
    ) -> None:
        try:
            from ultralytics import YOLOWorld
        except ModuleNotFoundError as exc:
            msg = "ultralytics bagimliligi eksik."
            raise DependencyMissingError(msg) from exc
        _device, device_name = _resolve_torch_device()
        self.device_name = device_name
        self.score_threshold = score_threshold
        self.image_size = image_size
        self.prompts = list(prompts)
        self.model = YOLOWorld(str(model_path))
        self.model.set_classes(self.prompts)

    def predict_roi(self, frame, roi_bbox: BoundingBox | None) -> list[ObjectDetectionResult]:  # noqa: ANN001
        if roi_bbox is None:
            return []
        crop = frame[roi_bbox.y_min:roi_bbox.y_max, roi_bbox.x_min:roi_bbox.x_max]
        if crop.size == 0:
            return []
        prediction = self.model.predict(
            source=crop,
            conf=self.score_threshold,
            imgsz=self.image_size,
            device=self.device_name,
            verbose=False,
        )[0]
        detections: list[ObjectDetectionResult] = []
        if prediction.boxes is None:
            return detections
        names = prediction.names
        for box in prediction.boxes:
            confidence = float(box.conf.item())
            if confidence < self.score_threshold:
                continue
            cls_index = int(box.cls.item())
            label = str(names.get(cls_index, cls_index)).lower()
            x_min, y_min, x_max, y_max = map(int, box.xyxy[0].tolist())
            if x_max <= x_min or y_max <= y_min:
                continue
            detections.append(
                ObjectDetectionResult(
                    label=label,
                    confidence=confidence,
                    bbox=BoundingBox(
                        x_min=roi_bbox.x_min + x_min,
                        y_min=roi_bbox.y_min + y_min,
                        x_max=roi_bbox.x_min + x_max,
                        y_max=roi_bbox.y_min + y_max,
                    ),
                )
            )
        return detections


class SixDRepNetFaceOrientationModel:
    def __init__(self, *, face_expand_ratio: float = 0.35) -> None:
        try:
            import importlib.util
            import sys

            package_spec = importlib.util.find_spec("sixdrepnet")
            if package_spec is None or package_spec.origin is None:
                raise ModuleNotFoundError("sixdrepnet")
            package_dir = str(Path(package_spec.origin).resolve().parent)
            if package_dir not in sys.path:
                sys.path.insert(0, package_dir)
            from sixdrepnet import SixDRepNet
        except ModuleNotFoundError as exc:
            msg = "sixdrepnet bagimliligi eksik."
            raise DependencyMissingError(msg) from exc
        _device, device_name = _resolve_torch_device()
        self.device_name = device_name
        self.face_expand_ratio = face_expand_ratio
        gpu_id = 0 if device_name.startswith("cuda") else -1
        self.model = SixDRepNet(gpu_id=gpu_id)

    def _expanded_face_bbox(
        self,
        face_bbox: BoundingBox,
        frame_shape: tuple[int, int, int] | tuple[int, int],
        *,
        region_bbox: BoundingBox | None = None,
    ) -> BoundingBox:
        expanded = _expand_bbox(face_bbox, frame_shape, self.face_expand_ratio)
        if region_bbox is None:
            return expanded
        return BoundingBox(
            x_min=max(region_bbox.x_min, expanded.x_min),
            y_min=max(region_bbox.y_min, expanded.y_min),
            x_max=min(region_bbox.x_max, expanded.x_max),
            y_max=min(region_bbox.y_max, expanded.y_max),
        )

    def predict_face(
        self,
        frame,
        face_bbox: BoundingBox | None,
        *,
        region_bbox: BoundingBox | None = None,
    ) -> FaceOrientationResult | None:  # noqa: ANN001
        if face_bbox is None:
            return None
        crop_bbox = self._expanded_face_bbox(face_bbox, frame.shape, region_bbox=region_bbox)
        crop = frame[crop_bbox.y_min:crop_bbox.y_max, crop_bbox.x_min:crop_bbox.x_max]
        if crop.size == 0:
            return None
        pitch, yaw, roll = self.model.predict(crop)
        return FaceOrientationResult(
            pitch=float(pitch[0]),
            yaw=float(yaw[0]),
            roll=float(roll[0]),
        )


class FaceAnchorModel:
    def __init__(self, model_path: str | Path, min_confidence: float, image_size: int = 640) -> None:
        try:
            from insightface.model_zoo.scrfd import SCRFD
        except ModuleNotFoundError as exc:
            msg = "insightface bagimliligi eksik."
            raise DependencyMissingError(msg) from exc
        model_asset_path = Path(model_path)
        if not model_asset_path.exists():
            msg = f"Driver anchor modeli bulunamadi: {model_asset_path}"
            raise ModelArtifactError(msg)
        self.min_confidence = min_confidence
        self.image_size = max(160, int(image_size))
        session = create_onnxruntime_cuda_session(model_asset_path)
        self.face_detection = SCRFD(model_file=str(model_asset_path), session=session)
        self.face_detection.prepare(ctx_id=0, input_size=(self.image_size, self.image_size), det_thresh=min_confidence)

    def detect_roi(self, frame, roi_bbox: BoundingBox | None) -> list[FaceAnchorResult]:  # noqa: ANN001
        if roi_bbox is None:
            return []
        crop = frame[roi_bbox.y_min:roi_bbox.y_max, roi_bbox.x_min:roi_bbox.x_max]
        if crop.size == 0:
            return []
        detections: list[FaceAnchorResult] = []
        result, _kps = self.face_detection.detect(crop, max_num=0)
        if result is None or len(result) == 0:
            return detections
        crop_height, crop_width = crop.shape[:2]
        for detection in result:
            score = float(detection[4])
            if score < self.min_confidence:
                continue
            x_min = max(0, int(detection[0]))
            y_min = max(0, int(detection[1]))
            x_max = min(crop_width, int(detection[2]))
            y_max = min(crop_height, int(detection[3]))
            if x_max <= x_min or y_max <= y_min:
                continue
            detections.append(
                FaceAnchorResult(
                    bbox=BoundingBox(
                        x_min=roi_bbox.x_min + x_min,
                        y_min=roi_bbox.y_min + y_min,
                        x_max=roi_bbox.x_min + x_max,
                        y_max=roi_bbox.y_min + y_max,
                    ),
                    confidence=score,
                )
            )
        return detections


class RoboflowSmokingDetectorModel:
    def __init__(
        self,
        *,
        api_key: str,
        workspace: str,
        project: str,
        version: int,
        confidence: int,
        overlap: int,
        api_url: str,
        api_resolve: str | None = None,
        verify_ssl: bool = True,
    ) -> None:
        self.api_key = api_key
        self.workspace = workspace
        self.project = project
        self.version = version
        self.confidence = confidence
        self.overlap = overlap
        self.api_url_base = api_url.rstrip("/")
        self.api_resolves = [item.strip() for item in (api_resolve or "").split(",") if item.strip()]
        self.verify_ssl = verify_ssl
        self.score_threshold = confidence / 100.0

    def _predict_png_path(self, image_path: Path) -> list[dict[str, object]]:
        with Image.open(image_path).convert("RGB") as image:
            buffered = io.BytesIO()
            image.save(buffered, format="PNG")
        img_str = base64.b64encode(buffered.getvalue()).decode("ascii")
        params = {
            "api_key": self.api_key,
            "name": "YOUR_IMAGE.png",
            "overlap": str(self.overlap),
            "confidence": str(self.confidence),
            "stroke": "1",
            "labels": "false",
            "format": "json",
        }
        request_url = requests.Request(
            "POST",
            f"{self.api_url_base}/{self.project}/{self.version}",
            params=params,
        ).prepare().url
        if request_url is None:
            raise ModelArtifactError("Roboflow request URL olusturulamadi.")
        if self.api_resolves:
            with tempfile.NamedTemporaryFile("w", suffix=".b64.txt", delete=False, encoding="ascii") as payload_file:
                payload_file.write(img_str)
                payload_path = Path(payload_file.name)
            last_error: subprocess.CalledProcessError | None = None
            try:
                for resolve_entry in self.api_resolves:
                    command = [
                        "curl.exe",
                        "--silent",
                        "--show-error",
                        "--http1.1",
                        "--request",
                        "POST",
                        "--url",
                        request_url,
                        "--header",
                        "Content-Type: application/x-www-form-urlencoded",
                        "--data-binary",
                        f"@{payload_path}",
                        "--resolve",
                        resolve_entry,
                    ]
                    if not self.verify_ssl:
                        command.append("--insecure")
                    result = subprocess.run(command, text=True, capture_output=True)
                    if result.returncode == 0:
                        payload = json.loads(result.stdout)
                        break
                    last_error = subprocess.CalledProcessError(
                        result.returncode,
                        command,
                        output=result.stdout,
                        stderr=result.stderr,
                    )
                else:
                    if last_error is not None:
                        raise last_error
                    raise ModelArtifactError("Roboflow smoking request basarisiz oldu.")
            finally:
                payload_path.unlink(missing_ok=True)
        else:
            response = requests.post(
                request_url,
                data=img_str,
                headers={"Content-Type": "application/x-www-form-urlencoded"},
                timeout=120,
                verify=self.verify_ssl,
            )
            response.raise_for_status()
            payload = response.json()
        cleaned: list[dict[str, object]] = []
        for prediction in payload.get("predictions", []):
            cleaned.append(
                {
                    "x": float(prediction["x"]),
                    "y": float(prediction["y"]),
                    "width": float(prediction["width"]),
                    "height": float(prediction["height"]),
                    "confidence": float(prediction["confidence"]),
                    "class": str(prediction.get("class", "cigarette")),
                }
            )
        return cleaned

    def predict_roi(self, frame, roi_bbox: BoundingBox | None) -> list[ObjectDetectionResult]:  # noqa: ANN001
        if roi_bbox is None:
            return []
        crop = frame[roi_bbox.y_min:roi_bbox.y_max, roi_bbox.x_min:roi_bbox.x_max]
        if crop.size == 0:
            return []
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp_file:
            tmp_path = Path(tmp_file.name)
        try:
            cv2.imwrite(str(tmp_path), crop)
            predictions = self._predict_png_path(tmp_path)
        finally:
            tmp_path.unlink(missing_ok=True)
        results: list[ObjectDetectionResult] = []
        for prediction in predictions:
            confidence = float(prediction["confidence"])
            if confidence < self.score_threshold:
                continue
            x = float(prediction["x"])
            y = float(prediction["y"])
            width = float(prediction["width"])
            height = float(prediction["height"])
            rel_bbox = BoundingBox(
                x_min=max(0, int(round(x - (width / 2.0)))),
                y_min=max(0, int(round(y - (height / 2.0)))),
                x_max=max(1, int(round(x + (width / 2.0)))),
                y_max=max(1, int(round(y + (height / 2.0)))),
            )
            results.append(
                ObjectDetectionResult(
                    label=str(prediction["class"]),
                    confidence=confidence,
                    bbox=BoundingBox(
                        x_min=roi_bbox.x_min + rel_bbox.x_min,
                        y_min=roi_bbox.y_min + rel_bbox.y_min,
                        x_max=roi_bbox.x_min + rel_bbox.x_max,
                        y_max=roi_bbox.y_min + rel_bbox.y_max,
                    ),
                )
            )
        return results


class PaddleOCROnnxModel:
    def __init__(
        self,
        allowlist: str | None,
        min_text_length: int,
        max_text_length: int,
        min_confidence: float,
        bbox_expand_ratio: float,
        clahe_clip_limit: float,
        bilateral_diameter: int,
        upscale_factor: float,
        det_model_path: str | Path | None = None,
        rec_model_path: str | Path | None = None,
        rec_char_dict_path: str | Path | None = None,
    ) -> None:
        det_model = Path(det_model_path) if det_model_path is not None else None
        rec_model = Path(rec_model_path) if rec_model_path is not None else None
        dict_path = Path(rec_char_dict_path) if rec_char_dict_path is not None else None
        for required_path in [rec_model, dict_path]:
            if required_path is not None and not required_path.exists():
                msg = f"PaddleOCR artefakti bulunamadi: {required_path}"
                raise ModelArtifactError(msg)
        try:
            from onnx_ocr.predict_rec import TextRecognizer
            from onnx_ocr.utils import infer_args
        except ModuleNotFoundError as exc:
            msg = "onnx-paddleocr bagimliligi eksik."
            raise DependencyMissingError(msg) from exc
        probe = probe_onnxruntime_cuda_session(rec_model)
        if not bool(probe["session_uses_cuda"]):
            missing = ", ".join(str(name) for name in probe["missing_dlls"]) or "none"
            msg = f"ONNX Runtime CUDA acilamadi: {probe['detail']} | eksik_dll={missing}"
            raise ModelArtifactError(msg)
        parser = infer_args()
        inference_args_dict = {action.dest: action.default for action in parser._actions}
        params = argparse.Namespace(**inference_args_dict)
        # Build the canonical ORT CUDA session ourselves so the package default
        # cannot drop cuDNN convs into fallback mode.
        params.use_gpu = False
        params.use_angle_cls = False
        params.drop_score = min_confidence
        params.rec_model_dir = str(rec_model)
        params.rec_char_dict_path = str(dict_path)
        self.engine = TextRecognizer(params)
        self.engine.rec_onnx_session = create_onnxruntime_cuda_session(rec_model)
        self.engine.rec_input_name = self.engine.get_input_name(self.engine.rec_onnx_session)
        self.engine.rec_output_name = self.engine.get_output_name(self.engine.rec_onnx_session)
        self.allowlist = allowlist
        self.min_text_length = min_text_length
        self.max_text_length = max_text_length
        self.min_confidence = min_confidence
        self.bbox_expand_ratio = bbox_expand_ratio
        self.clahe_clip_limit = clahe_clip_limit
        self.bilateral_diameter = bilateral_diameter
        self.upscale_factor = upscale_factor
        self.regex_pattern = re.compile(r"^[0-9]{2}[A-Z]{1,3}[0-9]{2,4}$")

    def predict_plate(self, frame, plate_bbox: BoundingBox | None) -> OCRResult:  # noqa: ANN001
        if plate_bbox is None:
            return OCRResult(text=None, confidence=None, bbox=None)
        crop_bbox = _expand_bbox(plate_bbox, frame.shape, self.bbox_expand_ratio)
        crop = frame[crop_bbox.y_min:crop_bbox.y_max, crop_bbox.x_min:crop_bbox.x_max]
        if crop.size == 0:
            return OCRResult(text=None, confidence=None, bbox=plate_bbox)
        processed = self._preprocess(crop)
        try:
            results = self.engine([processed])
        except Exception:
            return OCRResult(text=None, confidence=None, bbox=plate_bbox)
        if not results:
            return OCRResult(text=None, confidence=None, bbox=plate_bbox)
        best_text = None
        best_confidence = None
        best_score = -1.0
        for item in results:
            if not isinstance(item, (list, tuple)) or len(item) < 2:
                continue
            text = str(item[0])
            confidence = float(item[1])
            normalized_text = re.sub(r"[^A-Z0-9]", "", text.upper())
            if self.allowlist is not None:
                normalized_text = "".join(ch for ch in normalized_text if ch in self.allowlist)
            if not (self.min_text_length <= len(normalized_text) <= self.max_text_length):
                continue
            if confidence < self.min_confidence:
                continue
            regex_bonus = 0.2 if self.regex_pattern.match(normalized_text) else 0.0
            alnum_bonus = 0.1 if any(ch.isdigit() for ch in normalized_text) and any(ch.isalpha() for ch in normalized_text) else 0.0
            score = confidence + regex_bonus + alnum_bonus
            if score > best_score:
                best_score = score
                best_text = normalized_text
                best_confidence = confidence
        return OCRResult(text=best_text, confidence=best_confidence, bbox=plate_bbox)

    def _preprocess(self, crop: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=self.clahe_clip_limit, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
        gray = cv2.bilateralFilter(gray, self.bilateral_diameter, 75, 75)
        if self.upscale_factor > 1.0:
            gray = cv2.resize(
                gray,
                None,
                fx=self.upscale_factor,
                fy=self.upscale_factor,
                interpolation=cv2.INTER_CUBIC,
            )
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


class BehaviorModel:
    def __init__(self, weights_path: Path) -> None:
        if not weights_path.exists():
            msg = f"Davranis agirligi bulunamadi: {weights_path}"
            raise ModelArtifactError(msg)
        try:
            import torch
        except ModuleNotFoundError as exc:
            msg = "torch bagimliligi eksik."
            raise DependencyMissingError(msg) from exc
        self.device, _device_name = _resolve_torch_device()
        checkpoint = torch.load(weights_path, map_location=self.device)
        self.index_to_label = {index: label for label, index in checkpoint["label_to_index"].items()}
        self.torch = torch
        self.image_size = int(checkpoint["config"]["model"]["image_size"])
        self.clip_length = int(checkpoint["config"]["model"].get("clip_length", 1))
        self.model_type = str(checkpoint.get("model_type", "mobilenet"))
        if self.model_type != "tsm":
            msg = f"Canonical davranis modeli TSM olmali, gelen tur: {self.model_type}"
            raise ModelArtifactError(msg)
        self.model = build_tsm_model(
            len(self.index_to_label),
            num_segments=self.clip_length,
            pretrained=False,
        ).to(self.device)
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()

    def predict(self, frame_or_frames) -> BehaviorResult:  # noqa: ANN001
        if frame_or_frames is None or not isinstance(frame_or_frames, list) or len(frame_or_frames) < self.clip_length:
            return BehaviorResult(label="normal", confidence=0.0)
        frames = frame_or_frames[-self.clip_length :]
        tensors = []
        for frame in frames:
            if frame is None or getattr(frame, "size", 0) == 0:
                return BehaviorResult(label="normal", confidence=0.0)
            image = cv2.resize(frame, (self.image_size, self.image_size))
            tensors.append(self.torch.from_numpy(image.transpose(2, 0, 1)).float() / 255.0)
        tensor = self.torch.stack(tensors, dim=0).unsqueeze(0).to(self.device)
        with self.torch.no_grad():
            logits = self.model(tensor)
            probabilities = logits.softmax(1)
            confidence, index = probabilities.max(1)
        return BehaviorResult(
            label=self.index_to_label[int(index.item())],
            confidence=float(confidence.item()),
        )
