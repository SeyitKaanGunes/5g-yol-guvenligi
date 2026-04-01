from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from _bootstrap import bootstrap

bootstrap()

from pipeline.config import load_yaml
from pipeline.runtime.components import DetectorModel, FaceAnchorModel, PaddleOCROnnxModel, PhoneDetectorModel, PlateDetectorModel
from pipeline.runtime.tracker import TrackManager
from pipeline.schemas import BoundingBox


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--sample-every-n-frames", type=int, default=6)
    parser.add_argument("videos", nargs="+")
    args = parser.parse_args()

    config = load_yaml(args.config)
    vehicle_detector = DetectorModel(
        model_path=str(config["vehicle_detector"]["model_path"]),
        score_threshold=float(config["vehicle_detector"]["score_threshold"]),
        class_names=list(config["vehicle_detector"]["class_names"]),
        image_size=int(config["vehicle_detector"]["image_size"]),
    )
    plate_model_path = Path(str(config["plate_detector"]["model_path"]))
    if not plate_model_path.is_absolute():
        plate_model_path = Path.cwd() / plate_model_path
    plate_detector = PlateDetectorModel(
        model_path=plate_model_path,
        score_threshold=float(config["plate_detector"]["score_threshold"]),
        image_size=int(config["plate_detector"]["image_size"]),
    )
    face_detector = FaceAnchorModel(
        model_path=str(config["driver_anchor"]["model_path"]),
        min_confidence=float(config["driver_anchor"]["min_confidence"]),
        image_size=int(config["driver_anchor"].get("image_size", 640)),
    )
    phone_detector = PhoneDetectorModel(
        model_path=str(config["phone_detector"]["model_path"]),
        score_threshold=float(config["phone_detector"]["score_threshold"]),
        image_size=int(config["phone_detector"]["image_size"]),
        class_name=str(config["phone_detector"]["class_name"]),
    )
    ocr = PaddleOCROnnxModel(
        allowlist=str(config["ocr_consensus"]["allowlist"]),
        min_text_length=int(config["ocr_consensus"]["min_text_length"]),
        max_text_length=int(config["ocr_consensus"]["max_text_length"]),
        min_confidence=float(config["ocr_consensus"]["min_confidence"]),
        bbox_expand_ratio=float(config["ocr_consensus"]["bbox_expand_ratio"]),
        clahe_clip_limit=float(config["ocr_consensus"]["clahe_clip_limit"]),
        bilateral_diameter=int(config["ocr_consensus"]["bilateral_diameter"]),
        upscale_factor=float(config["ocr_consensus"]["upscale_factor"]),
        det_model_path=str(config["ocr_consensus"]["det_model_path"]),
        rec_model_path=str(config["ocr_consensus"]["rec_model_path"]),
        rec_char_dict_path=str(config["ocr_consensus"]["rec_char_dict_path"]),
    )
    tracker = TrackManager(
        track_high_thresh=float(config["tracker"]["track_high_thresh"]),
        track_low_thresh=float(config["tracker"]["track_low_thresh"]),
        new_track_thresh=float(config["tracker"]["new_track_thresh"]),
        match_thresh=float(config["tracker"]["match_thresh"]),
        track_buffer=int(config["tracker"]["track_buffer"]),
        max_candidates_per_frame=int(config["tracker"]["max_candidates_per_frame"]),
        min_vehicle_area_ratio=float(config["tracker"]["min_vehicle_area_ratio"]),
        motion_window_frames=int(config["tracker"]["motion_window_frames"]),
        moving_displacement_px=float(config["tracker"]["moving_displacement_px"]),
        stationary_displacement_px=float(config["tracker"]["stationary_displacement_px"]),
        warmup_hits=int(config["tracker"]["warmup_hits"]),
        lost_ttl_frames=int(config["tracker"]["lost_ttl_frames"]),
        switch_margin=float(config["tracker"]["switch_margin"]),
        switch_confirm_frames=int(config["tracker"]["switch_confirm_frames"]),
        weights={key: float(value) for key, value in config["tracker"]["weights"].items()},
    )

    output_dir = Path(args.output_dir)
    frames_dir = output_dir / "frames"
    vehicle_dir = output_dir / "vehicle_crops"
    plate_dir = output_dir / "plate_crops"
    driver_dir = output_dir / "driver_crops"
    for directory in [frames_dir, vehicle_dir, plate_dir, driver_dir]:
        directory.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, object]] = []
    sample_index = 0
    for video_arg in args.videos:
        capture = cv2.VideoCapture(str(video_arg))
        frame_index = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frame_index += 1
            if frame_index % args.sample_every_n_frames != 0:
                continue
            detections = vehicle_detector.predict(frame)
            selection = tracker.update(detections, frame.shape)
            if selection.primary_track is None:
                continue
            vehicle_bbox = selection.primary_track.bbox
            frame_name = f"{Path(video_arg).stem}_{frame_index:06d}_{sample_index:05d}.jpg"
            frame_path = frames_dir / frame_name
            cv2.imwrite(str(frame_path), frame)
            vehicle_crop = frame[vehicle_bbox.y_min:vehicle_bbox.y_max, vehicle_bbox.x_min:vehicle_bbox.x_max]
            vehicle_crop_path = vehicle_dir / frame_name
            if vehicle_crop.size != 0:
                cv2.imwrite(str(vehicle_crop_path), vehicle_crop)

            plate_detection = plate_detector.predict_vehicle(frame, vehicle_bbox)
            plate_text = None
            plate_crop_path = None
            if plate_detection is not None:
                plate_crop = frame[plate_detection.bbox.y_min:plate_detection.bbox.y_max, plate_detection.bbox.x_min:plate_detection.bbox.x_max]
                if plate_crop.size != 0:
                    plate_crop_path = plate_dir / frame_name
                    cv2.imwrite(str(plate_crop_path), plate_crop)
                plate_text = ocr.predict_plate(frame, plate_detection.bbox).text

            faces = face_detector.detect_roi(frame, vehicle_bbox)
            phone_boxes = phone_detector.predict_roi(frame, vehicle_bbox)
            driver_crop_path = None
            if faces:
                face = faces[0].bbox
                driver_crop = frame[face.y_min:face.y_max, face.x_min:face.x_max]
                if driver_crop.size != 0:
                    driver_crop_path = driver_dir / frame_name
                    cv2.imwrite(str(driver_crop_path), driver_crop)

            records.append(
                {
                    "sample_id": f"manual-cal-{sample_index}",
                    "video": Path(video_arg).name,
                    "frame_index": frame_index,
                    "frame_path": str(frame_path.resolve()),
                    "vehicle_crop_path": str(vehicle_crop_path.resolve()) if vehicle_crop.size != 0 else None,
                    "plate_crop_path": str(plate_crop_path.resolve()) if plate_crop_path is not None else None,
                    "driver_crop_path": str(driver_crop_path.resolve()) if driver_crop_path is not None else None,
                    "vehicle_bbox": vehicle_bbox.model_dump(),
                    "plate_bbox": plate_detection.bbox.model_dump() if plate_detection is not None else None,
                    "plate_text_pred": plate_text,
                    "face_bbox": faces[0].bbox.model_dump() if faces else None,
                    "phone_boxes": [box.bbox.model_dump() for box in phone_boxes],
                }
            )
            sample_index += 1
        capture.release()

    manifest_path = output_dir / "manual_calibration_candidates.jsonl"
    with manifest_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=True))
            handle.write("\n")
    print(f"Manuel kalibrasyon adaylari yazildi: {manifest_path}")


if __name__ == "__main__":
    main()
