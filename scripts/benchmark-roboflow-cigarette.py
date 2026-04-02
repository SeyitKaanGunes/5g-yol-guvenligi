from __future__ import annotations

"""Debug benchmark for the selected cigarette ROI strategy.

`TASK-CIG-AB-001` concluded with `mouth_roi` as the winning crop strategy.
The previous `driver_roi_110` A/B path was removed in the same task closure.
"""

import argparse
import base64
import io
import json
import os
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import requests
from PIL import Image

from _bootstrap import bootstrap

bootstrap()

from pipeline.config import load_yaml
from pipeline.exceptions import ModelArtifactError
from pipeline.runtime.cigarette_debug import bbox_center_ratios
from pipeline.runtime.cigarette_debug import is_edge_pinned
from pipeline.runtime.cigarette_debug import make_mouth_roi
from pipeline.runtime.components import DetectorModel, FaceAnchorModel
from pipeline.runtime.offline_runner import OfflinePipeline, write_annotated_video
from pipeline.schemas import BoundingBox

STRATEGY_NAME = "mouth_roi"
STRATEGIES = (STRATEGY_NAME,)
ROI_COLORS = {
    STRATEGY_NAME: (0, 255, 255),
}
BOX_COLORS = {
    STRATEGY_NAME: (0, 0, 255),
}


def _load_project_env(env_path: Path) -> None:
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'\"")
        if key and key not in os.environ:
            os.environ[key] = value


class RoboflowCigaretteModel:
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
        api_host_header: str | None,
        api_resolve: str | None,
        verify_ssl: bool,
    ) -> None:
        self.api_key = api_key
        self.workspace = workspace
        self.project = project
        self.version = version
        self.api_url_base = api_url.rstrip("/")
        self.api_host_header = api_host_header
        self.api_resolves = [
            item.strip()
            for item in (api_resolve or "").split(",")
            if item.strip()
        ]
        self.verify_ssl = verify_ssl
        self.positive_threshold = confidence / 100.0
        self.query_confidence = max(10, confidence - 15)
        self.near_threshold = max(0.10, self.positive_threshold - 0.15)
        self.overlap = overlap

    def predict_crop(self, image_path: Path) -> list[dict[str, object]]:
        with Image.open(image_path).convert("RGB") as image:
            buffered = io.BytesIO()
            image.save(buffered, format="PNG")
        img_str = base64.b64encode(buffered.getvalue()).decode("ascii")
        params = {
            "api_key": self.api_key,
            "name": "YOUR_IMAGE.png",
            "overlap": str(self.overlap),
            "confidence": str(self.query_confidence),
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
            payload_path = image_path.with_suffix(image_path.suffix + ".b64.txt")
            payload_path.write_text(img_str, encoding="ascii")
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
                    result = subprocess.run(
                        command,
                        text=True,
                        capture_output=True,
                    )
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
                    raise ModelArtifactError("Roboflow curl request basarisiz oldu.")
            finally:
                payload_path.unlink(missing_ok=True)
        else:
            headers = {"Content-Type": "application/x-www-form-urlencoded"}
            if self.api_host_header:
                headers["Host"] = self.api_host_header
            response = requests.post(
                request_url,
                data=img_str,
                headers=headers,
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
                    "class": str(prediction.get("class", "")),
                    "class_id": int(prediction.get("class_id", 0)),
                    "detection_id": str(prediction.get("detection_id", "")),
                }
            )
        return cleaned


def _write_jsonl(path: Path, records: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False))
            handle.write("\n")


def _mean(values: list[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def _normalize_prediction_bbox(prediction: dict[str, object]) -> BoundingBox:
    x = float(prediction["x"])
    y = float(prediction["y"])
    width = float(prediction["width"])
    height = float(prediction["height"])
    x_min = max(0, int(round(x - (width / 2.0))))
    y_min = max(0, int(round(y - (height / 2.0))))
    x_max = max(x_min + 1, int(round(x + (width / 2.0))))
    y_max = max(y_min + 1, int(round(y + (height / 2.0))))
    return BoundingBox(x_min=x_min, y_min=y_min, x_max=x_max, y_max=y_max)


def _absolute_bbox(
    prediction: dict[str, object],
    roi_bbox_high: BoundingBox,
    high_frame: np.ndarray,
    low_frame: np.ndarray,
) -> BoundingBox:
    rel = _normalize_prediction_bbox(prediction)
    high_bbox = BoundingBox(
        x_min=roi_bbox_high.x_min + rel.x_min,
        y_min=roi_bbox_high.y_min + rel.y_min,
        x_max=roi_bbox_high.x_min + rel.x_max,
        y_max=roi_bbox_high.y_min + rel.y_max,
    )
    scale_x = low_frame.shape[1] / float(high_frame.shape[1])
    scale_y = low_frame.shape[0] / float(high_frame.shape[0])
    x_min = max(0, int(round(high_bbox.x_min * scale_x)))
    y_min = max(0, int(round(high_bbox.y_min * scale_y)))
    x_max = max(x_min + 1, int(round(high_bbox.x_max * scale_x)))
    y_max = max(y_min + 1, int(round(high_bbox.y_max * scale_y)))
    return BoundingBox(x_min=x_min, y_min=y_min, x_max=x_max, y_max=y_max)


def _split_predictions(
    raw_predictions: list[dict[str, object]],
    *,
    positive_threshold: float,
    near_threshold: float,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    positives: list[dict[str, object]] = []
    near: list[dict[str, object]] = []
    for prediction in raw_predictions:
        confidence = float(prediction["confidence"])
        if confidence >= positive_threshold:
            positives.append(prediction)
        elif confidence >= near_threshold:
            near.append(prediction)
    return positives, near


def _build_pipeline(config_path: Path) -> OfflinePipeline:
    class _NoopCabinObjectDetector:
        def predict_roi(self, _frame, _roi_bbox):  # noqa: ANN001
            return []

    config = load_yaml(config_path)
    tracker = config["tracker"]
    pipeline_cfg = config["pipeline"]
    driver_anchor = config["driver_anchor"]
    vehicle = config["vehicle_detector"]
    anchor_model_path = Path(str(driver_anchor["model_path"]))
    if not anchor_model_path.is_absolute():
        anchor_model_path = (config_path.parent.parent / anchor_model_path).resolve()
    return OfflinePipeline(
        vehicle_detector=DetectorModel(
            str(vehicle["model_path"]),
            float(vehicle["score_threshold"]),
            list(vehicle["class_names"]),
            int(vehicle["image_size"]),
        ),
        plate_detector=None,
        face_anchor_model=FaceAnchorModel(
            anchor_model_path,
            float(driver_anchor["min_confidence"]),
            int(driver_anchor["image_size"]),
        ),
        phone_detector=None,
        smoking_detector=None,
        cabin_object_detector=_NoopCabinObjectDetector(),
        behavior_model=None,
        ocr_model=None,
        qod_scorer=None,
        model_version="roboflow-cigarette-ab",
        sample_every_n_frames=int(pipeline_cfg["sample_every_n_frames"]),
        max_analyzed_tracks_per_frame=int(pipeline_cfg["max_analyzed_tracks_per_frame"]),
        ocr_stride=int(pipeline_cfg["ocr_stride"]),
        low_quality_width=int(pipeline_cfg["low_quality"]["width"]),
        low_quality_height=int(pipeline_cfg["low_quality"]["height"]),
        high_quality_width=int(pipeline_cfg["high_quality"]["width"]),
        high_quality_height=int(pipeline_cfg["high_quality"]["height"]),
        draw_driver_roi=True,
        draw_debug_inset=True,
        debug_enabled=True,
        track_high_thresh=float(tracker["track_high_thresh"]),
        track_low_thresh=float(tracker["track_low_thresh"]),
        new_track_thresh=float(tracker["new_track_thresh"]),
        match_thresh=float(tracker["match_thresh"]),
        track_buffer=int(tracker["track_buffer"]),
        max_candidates_per_frame=int(tracker["max_candidates_per_frame"]),
        min_vehicle_area_ratio=float(tracker["min_vehicle_area_ratio"]),
        motion_window_frames=int(tracker["motion_window_frames"]),
        activation_displacement_px=float(tracker["activation_displacement_px"]),
        activation_velocity_px=float(tracker["activation_velocity_px"]),
        stationary_displacement_px=float(tracker["stationary_displacement_px"]),
        warmup_hits=int(tracker["warmup_hits"]),
        lost_ttl_frames=int(tracker["lost_ttl_frames"]),
        active_hold_stationary_frames=int(tracker["active_hold_stationary_frames"]),
        tracker_weights={key: float(value) for key, value in tracker["weights"].items()},
        anchor_hold_frames=int(driver_anchor["hold_frames"]),
        min_vehicle_visible_ratio=float(driver_anchor["min_vehicle_visible_ratio"]),
        face_search_top_offset_ratio=float(driver_anchor["face_search_top_offset_ratio"]),
        face_search_height_ratio=float(driver_anchor["face_search_height_ratio"]),
        face_search_side_margin_ratio=float(driver_anchor["face_search_side_margin_ratio"]),
        min_face_area_ratio=float(driver_anchor["min_face_area_ratio"]),
        max_face_center_y_ratio=float(driver_anchor["max_face_center_y_ratio"]),
        anchor_exit_edge_margin_ratio=float(driver_anchor["exit_edge_margin_ratio"]),
        anchor_exit_previous_iou_min=float(driver_anchor["exit_previous_iou_min"]),
        min_single_face_right_ratio=float(driver_anchor["min_single_face_right_ratio"]),
        previous_face_keep_iou_min=float(driver_anchor["previous_face_keep_iou_min"]),
        max_face_jump_x_ratio=float(driver_anchor["max_face_jump_x_ratio"]),
        max_face_jump_y_ratio=float(driver_anchor["max_face_jump_y_ratio"]),
        face_right_bias_weight=float(driver_anchor["selection_weights"]["right_bias"]),
        face_previous_iou_weight=float(driver_anchor["selection_weights"]["previous_iou"]),
        face_size_weight=float(driver_anchor["selection_weights"]["face_size"]),
        face_upper_weight=float(driver_anchor["selection_weights"]["upper_position"]),
        driver_roi_width_multiplier=float(driver_anchor["action_zone"]["width_multiplier"]),
        driver_roi_height_multiplier=float(driver_anchor["action_zone"]["height_multiplier"]),
        driver_roi_vertical_shift=float(driver_anchor["action_zone"]["vertical_shift"]),
    )


def _fit_panel(image: np.ndarray, width: int, height: int) -> np.ndarray:
    panel = np.zeros((height, width, 3), dtype=np.uint8)
    scale = min(width / max(1, image.shape[1]), height / max(1, image.shape[0]))
    resized = cv2.resize(
        image,
        (
            max(1, int(round(image.shape[1] * scale))),
            max(1, int(round(image.shape[0] * scale))),
        ),
        interpolation=cv2.INTER_AREA,
    )
    y_offset = (height - resized.shape[0]) // 2
    x_offset = (width - resized.shape[1]) // 2
    panel[
        y_offset : y_offset + resized.shape[0],
        x_offset : x_offset + resized.shape[1],
    ] = resized
    return panel


def _new_metrics() -> dict[str, dict[str, object]]:
    return {
        name: {
            "positive_frames": set(),
            "near_positive_frames": set(),
            "total_boxes": 0,
            "conf": [],
            "w": [],
            "h": [],
            "cx": [],
            "cy": [],
            "edge": [],
        }
        for name in STRATEGIES
    }


def _select_direct_face(
    pipeline: OfflinePipeline,
    faces,
    frame_bbox: BoundingBox,
    previous_face_bbox: BoundingBox | None,
) -> tuple[BoundingBox | None, list[str]]:
    tags: list[str] = []
    valid_faces: list[tuple[BoundingBox, float]] = []
    frame_area = max(1.0, float(frame_bbox.area))
    for face in faces:
        face_area_ratio = face.bbox.area / frame_area
        face_center_y = (face.bbox.y_min + face.bbox.y_max) / 2.0
        center_y_ratio = (face_center_y - frame_bbox.y_min) / max(
            1.0,
            float(frame_bbox.y_max - frame_bbox.y_min),
        )
        if face_area_ratio < pipeline.min_face_area_ratio:
            continue
        if center_y_ratio > 0.78:
            tags.append("driver_face_rejected_low_position")
            continue
        valid_faces.append((face.bbox, face.confidence))
    if not valid_faces:
        tags.append("driver_face_missing")
        return None, tags
    if previous_face_bbox is not None:
        valid_faces.sort(
            key=lambda item: (
                pipeline._iou(item[0], previous_face_bbox),
                item[0].area,
                item[1],
            ),
            reverse=True,
        )
    else:
        valid_faces.sort(key=lambda item: (item[0].area, item[1]), reverse=True)
    selected = valid_faces[0][0]
    tags.append("driver_face_selected_single")
    return selected, tags


def _annotate_strategy_roi(frame: np.ndarray, strategy_name: str, roi_bbox: BoundingBox) -> None:
    color = ROI_COLORS[strategy_name]
    cv2.rectangle(
        frame,
        (roi_bbox.x_min, roi_bbox.y_min),
        (roi_bbox.x_max, roi_bbox.y_max),
        color,
        2,
    )
    cv2.putText(
        frame,
        strategy_name,
        (roi_bbox.x_min, max(18, roi_bbox.y_min - 6)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        color,
        2,
        cv2.LINE_AA,
    )


def _process_strategies(
    *,
    input_stem: str,
    frame_index: int,
    case_id: str,
    low_frame: np.ndarray,
    high_frame: np.ndarray,
    low_region_bbox: BoundingBox,
    high_region_bbox: BoundingBox,
    driver_roi_low: BoundingBox,
    driver_roi_high: BoundingBox,
    face_bbox_low: BoundingBox,
    face_bbox_high: BoundingBox,
    tags: list[str],
    metrics: dict[str, dict[str, object]],
    records: list[dict[str, object]],
    annotated: np.ndarray,
    tmp_dir: Path,
    debug_dir: Path,
    model: RoboflowCigaretteModel,
) -> tuple[float, Path | None]:
    strategy_rois_high = {
        STRATEGY_NAME: make_mouth_roi(
            face_bbox_high,
            region_bbox=high_region_bbox,
            frame_shape=high_frame.shape,
        ),
    }
    scale_x = low_frame.shape[1] / float(high_frame.shape[1])
    scale_y = low_frame.shape[0] / float(high_frame.shape[0])
    strategy_rois_low = {
        name: BoundingBox(
            x_min=max(0, int(round(strategy_rois_high[name].x_min * scale_x))),
            y_min=max(0, int(round(strategy_rois_high[name].y_min * scale_y))),
            x_max=max(1, int(round(strategy_rois_high[name].x_max * scale_x))),
            y_max=max(1, int(round(strategy_rois_high[name].y_max * scale_y))),
        )
        for name in STRATEGIES
    }
    strategy_payloads: dict[str, dict[str, object]] = {}
    for strategy_name in STRATEGIES:
        roi_high = strategy_rois_high[strategy_name]
        roi_low = strategy_rois_low[strategy_name]
        crop = high_frame[roi_high.y_min:roi_high.y_max, roi_high.x_min:roi_high.x_max]
        crop_path = tmp_dir / f"{input_stem}_{frame_index:06d}_{case_id}_{strategy_name}.png"
        cv2.imwrite(str(crop_path), crop)
        raw_predictions = model.predict_crop(crop_path)
        positives, near = _split_predictions(
            raw_predictions,
            positive_threshold=model.positive_threshold,
            near_threshold=model.near_threshold,
        )
        positive_low_bboxes: list[BoundingBox] = []
        for prediction in positives:
            bbox = _absolute_bbox(prediction, roi_high, high_frame, low_frame)
            positive_low_bboxes.append(bbox)
            center_x_ratio, center_y_ratio = bbox_center_ratios(bbox, roi_low)
            metrics[strategy_name]["conf"].append(float(prediction["confidence"]))
            metrics[strategy_name]["w"].append(bbox.x_max - bbox.x_min)
            metrics[strategy_name]["h"].append(bbox.y_max - bbox.y_min)
            metrics[strategy_name]["cx"].append(center_x_ratio)
            metrics[strategy_name]["cy"].append(center_y_ratio)
            metrics[strategy_name]["edge"].append(is_edge_pinned(bbox, roi_low))
        if positives:
            metrics[strategy_name]["positive_frames"].add(frame_index)
            metrics[strategy_name]["total_boxes"] += len(positives)
        if near:
            metrics[strategy_name]["near_positive_frames"].add(frame_index)
        strategy_payloads[strategy_name] = {
            "roi_low": roi_low,
            "crop_path": crop_path,
            "raw_predictions": raw_predictions,
            "positive_predictions": positives,
            "near_predictions": near,
            "positive_low_bboxes": positive_low_bboxes,
        }
        _annotate_strategy_roi(annotated, strategy_name, roi_low)
        for bbox, prediction in zip(positive_low_bboxes, positives, strict=False):
            cv2.rectangle(
                annotated,
                (bbox.x_min, bbox.y_min),
                (bbox.x_max, bbox.y_max),
                BOX_COLORS[strategy_name],
                2,
            )
            cv2.putText(
                annotated,
                f"{strategy_name}:{float(prediction['confidence']):.2f}",
                (bbox.x_min, max(18, bbox.y_min - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.40,
                BOX_COLORS[strategy_name],
                2,
                cv2.LINE_AA,
            )
    case_peak = max(
        [0.0]
        + [
            float(prediction["confidence"])
            for name in STRATEGIES
            for prediction in (
                strategy_payloads[name]["positive_predictions"]
                + strategy_payloads[name]["near_predictions"]
            )
        ]
    )
    case_dir: Path | None = None
    if case_peak > 0.0:
        case_dir = debug_dir / f"{input_stem}_{frame_index:06d}_{case_id}"
        case_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(case_dir / "source.png"), low_frame)
        cv2.imwrite(str(case_dir / "source_annotated.png"), annotated)
        metadata = {
            "frame_index": frame_index,
            "case_id": case_id,
            "face_bbox": face_bbox_low.model_dump(),
            "driver_roi_bbox": driver_roi_low.model_dump(),
            "mouth_roi": strategy_rois_low[STRATEGY_NAME].model_dump(),
            "anchor_tags": tags,
            "region_bbox": low_region_bbox.model_dump(),
        }
        (case_dir / "metadata.json").write_text(
            json.dumps(metadata, indent=2),
            encoding="utf-8",
        )
        for strategy_name in STRATEGIES:
            raw_crop_path = case_dir / f"{strategy_name}_crop.png"
            shutil.copy2(strategy_payloads[strategy_name]["crop_path"], raw_crop_path)
            crop_image = cv2.imread(str(raw_crop_path))
            for prediction in strategy_payloads[strategy_name]["raw_predictions"]:
                bbox = _normalize_prediction_bbox(prediction)
                cv2.rectangle(
                    crop_image,
                    (bbox.x_min, bbox.y_min),
                    (bbox.x_max, bbox.y_max),
                    BOX_COLORS[strategy_name],
                    2,
                )
            cv2.imwrite(str(case_dir / f"{strategy_name}_crop_annotated.png"), crop_image)
            projected = []
            for bbox, prediction in zip(
                strategy_payloads[strategy_name]["positive_low_bboxes"],
                strategy_payloads[strategy_name]["positive_predictions"],
                strict=False,
            ):
                projected.append(
                    {
                        "bbox": bbox.model_dump(),
                        "confidence": float(prediction["confidence"]),
                    }
                )
            (case_dir / f"{strategy_name}_raw.json").write_text(
                json.dumps(
                    {
                        "roi_bbox": strategy_payloads[strategy_name]["roi_low"].model_dump(),
                        "raw_predictions": strategy_payloads[strategy_name]["raw_predictions"],
                        "positive_predictions": strategy_payloads[strategy_name]["positive_predictions"],
                        "near_predictions": strategy_payloads[strategy_name]["near_predictions"],
                        "projected_positive_bboxes": projected,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
    records.append(
        {
            "frame_index": frame_index,
            "case_id": case_id,
            "face_bbox": face_bbox_low.model_dump(),
            "driver_roi_bbox": driver_roi_low.model_dump(),
            "anchor_tags": tags,
            "strategies": {
                name: {
                    "roi_bbox": strategy_payloads[name]["roi_low"].model_dump(),
                    "raw_predictions": strategy_payloads[name]["raw_predictions"],
                    "positive_predictions": strategy_payloads[name]["positive_predictions"],
                    "near_predictions": strategy_payloads[name]["near_predictions"],
                    "projected_positive_bboxes": [
                        bbox.model_dump()
                        for bbox in strategy_payloads[name]["positive_low_bboxes"]
                    ],
                }
                for name in STRATEGIES
            },
        }
    )
    return case_peak, case_dir


def _build_report(
    *,
    input_name: str,
    mode: str,
    sampled_frames: int,
    input_frame_count: int,
    metrics: dict[str, dict[str, object]],
) -> dict[str, object]:
    report = {
        "video": input_name,
        "mode": mode,
        "sampled_frames": sampled_frames,
        "input_frame_count": input_frame_count,
        "strategies": {},
    }
    for name in STRATEGIES:
        report["strategies"][name] = {
            "positive_frame_count": len(metrics[name]["positive_frames"]),
            "near_positive_frame_count": len(metrics[name]["near_positive_frames"]),
            "total_boxes": int(metrics[name]["total_boxes"]),
            "mean_confidence": _mean(metrics[name]["conf"]),
            "mean_bbox_width": _mean(metrics[name]["w"]),
            "mean_bbox_height": _mean(metrics[name]["h"]),
            "mean_center_x_ratio": _mean(metrics[name]["cx"]),
            "mean_center_y_ratio": _mean(metrics[name]["cy"]),
            "edge_pinned_ratio": _mean([1.0 if item else 0.0 for item in metrics[name]["edge"]]),
        }
    return report


def _write_debug_sheet(best_case_dir: Path, output_path: Path) -> None:
    source = cv2.imread(str(best_case_dir / "source_annotated.png"))
    crop = cv2.imread(str(best_case_dir / f"{STRATEGY_NAME}_crop_annotated.png"))
    if source is None or crop is None:
        return
    canvas = np.zeros((1080, 1280, 3), dtype=np.uint8)
    canvas[:720, :] = _fit_panel(source, 1280, 720)
    canvas[720:, :] = _fit_panel(crop, 1280, 360)
    cv2.putText(
        canvas,
        "source + projected boxes",
        (20, 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        STRATEGY_NAME,
        (20, 760),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        ROI_COLORS[STRATEGY_NAME],
        2,
        cv2.LINE_AA,
    )
    cv2.imwrite(str(output_path), canvas)


def benchmark_vehicle_face_video(
    *,
    input_path: Path,
    output_dir: Path,
    pipeline: OfflinePipeline,
    model: RoboflowCigaretteModel,
    sample_every_n_frames: int,
) -> None:
    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise ModelArtifactError(f"Video acilamadi: {input_path}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 10.0
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    tmp_dir = output_dir / "_tmp"
    debug_dir = output_dir / "debug_frames"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    debug_dir.mkdir(parents=True, exist_ok=True)
    metrics = _new_metrics()
    records: list[dict[str, object]] = []
    annotated_frames: list[np.ndarray] = []
    best_case: tuple[float, Path] | None = None
    frame_index = 0
    sampled_frames = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if frame_index % sample_every_n_frames != 0:
            frame_index += 1
            continue
        sampled_frames += 1
        low_frame = pipeline._downscale(
            frame,
            pipeline.low_quality_width,
            pipeline.low_quality_height,
        )
        high_frame = frame.copy()
        annotated = low_frame.copy()
        detections = pipeline.vehicle_detector.predict(low_frame)
        selection = pipeline.tracker.update(detections, low_frame.shape)
        for track in pipeline._rank_active_tracks(selection.active_tracks):
            driver_roi, face_bbox, _face_conf, anchor_tags, visible_ratio = pipeline._resolve_driver_anchor(
                track.track_id,
                low_frame,
                track.bbox,
            )
            if (
                driver_roi is None
                or face_bbox is None
                or visible_ratio < pipeline.min_vehicle_visible_ratio
            ):
                continue
            high_driver = pipeline._scale_bbox(driver_roi, low_frame, high_frame)
            high_face = pipeline._scale_bbox(face_bbox, low_frame, high_frame)
            high_vehicle = pipeline._scale_bbox(track.bbox, low_frame, high_frame)
            if high_driver is None or high_face is None or high_vehicle is None:
                continue
            cv2.rectangle(
                annotated,
                (track.bbox.x_min, track.bbox.y_min),
                (track.bbox.x_max, track.bbox.y_max),
                (0, 255, 0),
                2,
            )
            cv2.rectangle(
                annotated,
                (face_bbox.x_min, face_bbox.y_min),
                (face_bbox.x_max, face_bbox.y_max),
                (255, 0, 0),
                2,
            )
            cv2.rectangle(
                annotated,
                (driver_roi.x_min, driver_roi.y_min),
                (driver_roi.x_max, driver_roi.y_max),
                (255, 255, 0),
                2,
            )
            case_peak, case_dir = _process_strategies(
                input_stem=input_path.stem,
                frame_index=frame_index,
                case_id=str(track.track_id),
                low_frame=low_frame,
                high_frame=high_frame,
                low_region_bbox=track.bbox,
                high_region_bbox=high_vehicle,
                driver_roi_low=driver_roi,
                driver_roi_high=high_driver,
                face_bbox_low=face_bbox,
                face_bbox_high=high_face,
                tags=anchor_tags,
                metrics=metrics,
                records=records,
                annotated=annotated,
                tmp_dir=tmp_dir,
                debug_dir=debug_dir,
                model=model,
            )
            if case_dir is not None and (best_case is None or case_peak > best_case[0]):
                best_case = (case_peak, case_dir)
        annotated_frames.append(annotated)
        frame_index += 1
    capture.release()
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(output_dir / "detections.jsonl", records)
    report = _build_report(
        input_name=input_path.name,
        mode="vehicle-face",
        sampled_frames=sampled_frames,
        input_frame_count=frame_count,
        metrics=metrics,
    )
    (output_dir / "report.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    (output_dir / "summary.json").write_text(
        json.dumps(
            {
                "sampled_frames": sampled_frames,
                "strategies": {
                    name: {
                        "positive_frame_count": report["strategies"][name]["positive_frame_count"],
                        "near_positive_frame_count": report["strategies"][name]["near_positive_frame_count"],
                        "total_boxes": report["strategies"][name]["total_boxes"],
                    }
                    for name in STRATEGIES
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    write_annotated_video(
        output_dir / "annotated.mp4",
        annotated_frames,
        fps=max(1.0, fps / sample_every_n_frames),
    )
    if best_case is not None:
        _write_debug_sheet(best_case[1], output_dir / "debug_sheet.png")


def benchmark_direct_face_video(
    *,
    input_path: Path,
    output_dir: Path,
    pipeline: OfflinePipeline,
    model: RoboflowCigaretteModel,
    sample_every_n_frames: int,
) -> None:
    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise ModelArtifactError(f"Video acilamadi: {input_path}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 10.0
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    tmp_dir = output_dir / "_tmp"
    debug_dir = output_dir / "debug_frames"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    debug_dir.mkdir(parents=True, exist_ok=True)
    metrics = _new_metrics()
    records: list[dict[str, object]] = []
    annotated_frames: list[np.ndarray] = []
    best_case: tuple[float, Path] | None = None
    frame_index = 0
    sampled_frames = 0
    previous_face_bbox: BoundingBox | None = None
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if frame_index % sample_every_n_frames != 0:
            frame_index += 1
            continue
        sampled_frames += 1
        low_frame = pipeline._downscale(
            frame,
            pipeline.low_quality_width,
            pipeline.low_quality_height,
        )
        high_frame = frame.copy()
        annotated = low_frame.copy()
        full_low = BoundingBox(
            x_min=0,
            y_min=0,
            x_max=low_frame.shape[1],
            y_max=low_frame.shape[0],
        )
        faces = pipeline.face_anchor_model.detect_roi(low_frame, full_low)
        selected_face_bbox, tags = _select_direct_face(
            pipeline,
            faces,
            full_low,
            previous_face_bbox,
        )
        if selected_face_bbox is None:
            records.append(
                {
                    "frame_index": frame_index,
                    "case_id": "direct-face",
                    "face_bbox": None,
                    "driver_roi_bbox": None,
                    "anchor_tags": tags,
                    "strategies": {},
                }
            )
            annotated_frames.append(annotated)
            frame_index += 1
            continue
        previous_face_bbox = selected_face_bbox
        driver_roi = pipeline._driver_roi_from_face(
            selected_face_bbox,
            low_frame.shape,
            full_low,
        )
        high_driver = pipeline._scale_bbox(driver_roi, low_frame, high_frame)
        high_face = pipeline._scale_bbox(selected_face_bbox, low_frame, high_frame)
        if high_driver is None or high_face is None:
            annotated_frames.append(annotated)
            frame_index += 1
            continue
        cv2.rectangle(
            annotated,
            (selected_face_bbox.x_min, selected_face_bbox.y_min),
            (selected_face_bbox.x_max, selected_face_bbox.y_max),
            (255, 0, 0),
            2,
        )
        cv2.rectangle(
            annotated,
            (driver_roi.x_min, driver_roi.y_min),
            (driver_roi.x_max, driver_roi.y_max),
            (255, 255, 0),
            2,
        )
        case_peak, case_dir = _process_strategies(
            input_stem=input_path.stem,
            frame_index=frame_index,
            case_id="direct-face",
            low_frame=low_frame,
            high_frame=high_frame,
            low_region_bbox=full_low,
            high_region_bbox=BoundingBox(
                x_min=0,
                y_min=0,
                x_max=high_frame.shape[1],
                y_max=high_frame.shape[0],
            ),
            driver_roi_low=driver_roi,
            driver_roi_high=high_driver,
            face_bbox_low=selected_face_bbox,
            face_bbox_high=high_face,
            tags=tags,
            metrics=metrics,
            records=records,
            annotated=annotated,
            tmp_dir=tmp_dir,
            debug_dir=debug_dir,
            model=model,
        )
        if case_dir is not None and (best_case is None or case_peak > best_case[0]):
            best_case = (case_peak, case_dir)
        annotated_frames.append(annotated)
        frame_index += 1
    capture.release()
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(output_dir / "detections.jsonl", records)
    report = _build_report(
        input_name=input_path.name,
        mode="direct-face",
        sampled_frames=sampled_frames,
        input_frame_count=frame_count,
        metrics=metrics,
    )
    (output_dir / "report.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    (output_dir / "summary.json").write_text(
        json.dumps(
            {
                "sampled_frames": sampled_frames,
                "strategies": {
                    name: {
                        "positive_frame_count": report["strategies"][name]["positive_frame_count"],
                        "near_positive_frame_count": report["strategies"][name]["near_positive_frame_count"],
                        "total_boxes": report["strategies"][name]["total_boxes"],
                    }
                    for name in STRATEGIES
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    write_annotated_video(
        output_dir / "annotated.mp4",
        annotated_frames,
        fps=max(1.0, fps / sample_every_n_frames),
    )
    if best_case is not None:
        _write_debug_sheet(best_case[1], output_dir / "debug_sheet.png")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--mode",
        choices=("vehicle-face", "direct-face"),
        required=True,
    )
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--workspace", default="cigarette-c6554")
    parser.add_argument("--project", default="cigarette-ghnlk")
    parser.add_argument("--version", type=int, default=3)
    parser.add_argument("--confidence", type=int, default=40)
    parser.add_argument("--overlap", type=int, default=30)
    parser.add_argument("--api-url", default="https://detect.roboflow.com")
    parser.add_argument("--api-host-header", default=None)
    parser.add_argument("--api-resolve", default=None)
    parser.add_argument("--insecure", action="store_true")
    parser.add_argument("--sample-every-n-frames", type=int, default=None)
    parser.add_argument("--output-root", default="artifacts/eval/roboflow_cigarette_ab")
    parser.add_argument("inputs", nargs="+")
    args = parser.parse_args()

    _load_project_env(Path(__file__).resolve().parents[1] / ".env")
    api_key = args.api_key or os.environ.get("ROBOFLOW_API_KEY")
    if not api_key:
        raise ModelArtifactError("Roboflow API anahtari gerekli.")
    pipeline = _build_pipeline(Path(args.config))
    model = RoboflowCigaretteModel(
        api_key=api_key,
        workspace=args.workspace,
        project=args.project,
        version=args.version,
        confidence=args.confidence,
        overlap=args.overlap,
        api_url=args.api_url,
        api_host_header=args.api_host_header,
        api_resolve=args.api_resolve,
        verify_ssl=not args.insecure,
    )
    if args.mode == "vehicle-face":
        sample_every_n_frames = args.sample_every_n_frames or pipeline.sample_every_n_frames
    else:
        sample_every_n_frames = args.sample_every_n_frames or 1
    for input_value in args.inputs:
        input_path = Path(input_value)
        output_dir = Path(args.output_root) / args.mode / input_path.stem
        if args.mode == "vehicle-face":
            benchmark_vehicle_face_video(
                input_path=input_path,
                output_dir=output_dir,
                pipeline=pipeline,
                model=model,
                sample_every_n_frames=sample_every_n_frames,
            )
        else:
            benchmark_direct_face_video(
                input_path=input_path,
                output_dir=output_dir,
                pipeline=pipeline,
                model=model,
                sample_every_n_frames=sample_every_n_frames,
            )


if __name__ == "__main__":
    main()
