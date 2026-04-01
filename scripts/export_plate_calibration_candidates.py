from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from _bootstrap import bootstrap

bootstrap()

from pipeline.runtime.components import DetectorModel, PaddleOCROnnxModel, PlateDetectorModel


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--sample-every-n-frames", type=int, default=6)
    parser.add_argument("videos", nargs="+")
    args = parser.parse_args()

    from pipeline.config import load_yaml

    config = load_yaml(args.config)
    detector = DetectorModel(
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

    output_dir = Path(args.output_dir)
    frames_dir = output_dir / "frames"
    crops_dir = output_dir / "plate_crops"
    frames_dir.mkdir(parents=True, exist_ok=True)
    crops_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, object]] = []
    record_index = 0

    for video_arg in args.videos:
        video_path = Path(video_arg)
        capture = cv2.VideoCapture(str(video_path))
        frame_index = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frame_index += 1
            if frame_index % args.sample_every_n_frames != 0:
                continue
            detections = detector.predict(frame)
            for detection in detections:
                plate_detection = plate_detector.predict_vehicle(frame, detection.vehicle_bbox)
                if plate_detection is None:
                    continue
                ocr_result = ocr.predict_plate(frame, plate_detection.bbox)
                frame_name = f"{video_path.stem}_{frame_index:06d}_{record_index:04d}.jpg"
                crop_name = f"{video_path.stem}_{frame_index:06d}_{record_index:04d}_plate.jpg"
                frame_path = frames_dir / frame_name
                crop_path = crops_dir / crop_name
                cv2.imwrite(str(frame_path), frame)
                crop = frame[plate_detection.bbox.y_min:plate_detection.bbox.y_max, plate_detection.bbox.x_min:plate_detection.bbox.x_max]
                if crop.size == 0:
                    continue
                cv2.imwrite(str(crop_path), crop)
                records.append(
                    {
                        "sample_id": f"plate-cal-{record_index}",
                        "video": video_path.name,
                        "frame_index": frame_index,
                        "frame_path": str(frame_path.resolve()),
                        "plate_crop_path": str(crop_path.resolve()),
                        "vehicle_bbox": detection.vehicle_bbox.model_dump(),
                        "predicted_plate_bbox": plate_detection.bbox.model_dump(),
                        "predicted_plate_text": ocr_result.text,
                        "predicted_plate_conf": ocr_result.confidence,
                    }
                )
                record_index += 1
        capture.release()

    manifest_path = output_dir / "candidates.jsonl"
    with manifest_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=True))
            handle.write("\n")
    print(f"Kalibrasyon adaylari yazildi: {manifest_path}")


if __name__ == "__main__":
    main()
