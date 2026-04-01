from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from _bootstrap import bootstrap

bootstrap()

from pipeline.config import load_yaml
from pipeline.runtime.components import DetectorModel, FaceAnchorModel
from pipeline.runtime.tracker import TrackManager
from pipeline.schemas import BoundingBox


def _relative_bbox(child_bbox: BoundingBox, parent_bbox: BoundingBox) -> BoundingBox:
    return BoundingBox(
        x_min=max(0, child_bbox.x_min - parent_bbox.x_min),
        y_min=max(0, child_bbox.y_min - parent_bbox.y_min),
        x_max=max(1, child_bbox.x_max - parent_bbox.x_min),
        y_max=max(1, child_bbox.y_max - parent_bbox.y_min),
    )


def _draw_preview(
    vehicle_crop,
    *,
    candidates: list[dict[str, object]],
):
    preview = vehicle_crop.copy()
    for candidate in candidates:
        bbox = BoundingBox(**candidate["bbox"])
        color = (0, 255, 0) if candidate["side"] == "left" else (255, 0, 255)
        cv2.rectangle(preview, (bbox.x_min, bbox.y_min), (bbox.x_max, bbox.y_max), color, 2)
        cv2.putText(
            preview,
            f"{candidate['side']}:{candidate['confidence']:.2f}",
            (bbox.x_min, max(20, bbox.y_min - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            2,
            cv2.LINE_AA,
        )
    return preview


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--sample-every-n-frames", type=int, default=6)
    parser.add_argument("videos", nargs="+")
    args = parser.parse_args()

    config = load_yaml(args.config)
    tracker_config = config["tracker"]
    driver_anchor_config = config["driver_anchor"]
    vehicle_detector = DetectorModel(
        model_path=str(config["vehicle_detector"]["model_path"]),
        score_threshold=float(config["vehicle_detector"]["score_threshold"]),
        class_names=list(config["vehicle_detector"]["class_names"]),
        image_size=int(config["vehicle_detector"]["image_size"]),
    )
    face_detector = FaceAnchorModel(
        model_path=str(driver_anchor_config["model_path"]),
        min_confidence=float(driver_anchor_config["min_confidence"]),
        image_size=int(driver_anchor_config.get("image_size", 640)),
    )
    tracker = TrackManager(
        track_high_thresh=float(tracker_config["track_high_thresh"]),
        track_low_thresh=float(tracker_config["track_low_thresh"]),
        new_track_thresh=float(tracker_config["new_track_thresh"]),
        match_thresh=float(tracker_config["match_thresh"]),
        track_buffer=int(tracker_config["track_buffer"]),
        max_candidates_per_frame=int(tracker_config["max_candidates_per_frame"]),
        min_vehicle_area_ratio=float(tracker_config["min_vehicle_area_ratio"]),
        motion_window_frames=int(tracker_config["motion_window_frames"]),
        activation_displacement_px=float(tracker_config["activation_displacement_px"]),
        activation_velocity_px=float(tracker_config["activation_velocity_px"]),
        stationary_displacement_px=float(tracker_config["stationary_displacement_px"]),
        warmup_hits=int(tracker_config["warmup_hits"]),
        lost_ttl_frames=int(tracker_config["lost_ttl_frames"]),
        active_hold_stationary_frames=int(tracker_config["active_hold_stationary_frames"]),
        weights={key: float(value) for key, value in tracker_config["weights"].items()},
    )
    output_dir = Path(args.output_dir)
    vehicle_dir = output_dir / "vehicle_crops"
    preview_dir = output_dir / "previews"
    vehicle_dir.mkdir(parents=True, exist_ok=True)
    preview_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, object]] = []
    sample_index = 0
    low_width = int(config["pipeline"]["low_quality"]["width"])
    low_height = int(config["pipeline"]["low_quality"]["height"])
    for video_arg in args.videos:
        capture = cv2.VideoCapture(str(video_arg))
        total_frames = max(1, int(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
        frame_index = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frame_index += 1
            if frame_index % args.sample_every_n_frames != 0:
                continue
            low_frame = cv2.resize(frame, (low_width, low_height))
            detections = vehicle_detector.predict(low_frame)
            selection = tracker.update(detections, low_frame.shape)
            for track in selection.visible_tracks[:2]:
                vehicle_crop = low_frame[track.bbox.y_min:track.bbox.y_max, track.bbox.x_min:track.bbox.x_max]
                if vehicle_crop.size == 0:
                    continue
                frame_ratio = frame_index / float(total_frames)
                split = "train" if frame_ratio < 0.7 else "val" if frame_ratio < 0.85 else "test"
                candidates: list[dict[str, object]] = []
                faces = face_detector.detect_roi(low_frame, track.bbox)
                vehicle_center_x = (track.bbox.x_min + track.bbox.x_max) / 2.0
                for face in faces:
                    relative_face = _relative_bbox(face.bbox, track.bbox)
                    face_center_x = (face.bbox.x_min + face.bbox.x_max) / 2.0
                    side = "right" if face_center_x >= vehicle_center_x else "left"
                    candidates.append(
                        {
                            "side": side,
                            "confidence": face.confidence,
                            "bbox": relative_face.model_dump(),
                        }
                    )
                sample_name = f"{Path(video_arg).stem}_{frame_index:06d}_{track.track_id}_{sample_index:05d}"
                vehicle_crop_path = vehicle_dir / f"{sample_name}.jpg"
                preview_path = preview_dir / f"{sample_name}.jpg"
                cv2.imwrite(str(vehicle_crop_path), vehicle_crop)
                preview = _draw_preview(
                    vehicle_crop,
                    candidates=candidates,
                )
                cv2.imwrite(str(preview_path), preview)
                records.append(
                    {
                        "sample_id": f"driver-anchor-{sample_index}",
                        "video": Path(video_arg).name,
                        "frame_index": frame_index,
                        "track_id": track.track_id,
                        "split": split,
                        "vehicle_state": track.state,
                        "vehicle_crop_path": str(vehicle_crop_path.resolve()),
                        "preview_path": str(preview_path.resolve()),
                        "vehicle_bbox": track.bbox.model_dump(),
                        "suggested_candidates": candidates,
                        "annotations": [],
                    }
                )
                sample_index += 1
        capture.release()
    manifest_path = output_dir / "driver_anchor_candidates.jsonl"
    with manifest_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=True))
            handle.write("\n")
    print(f"Driver-anchor adaylari yazildi: {manifest_path}")


if __name__ == "__main__":
    main()
