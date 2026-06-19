from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from .config import PipelineConfig
from .vehicle import denormalize_polygon


def _as_int_point(point: list[float] | None) -> tuple[int, int] | None:
    if point is None:
        return None
    return int(round(point[0])), int(round(point[1]))


def _as_int_box(box: list[float] | None) -> tuple[int, int, int, int] | None:
    if box is None:
        return None
    return tuple(int(round(value)) for value in box)


class AnnotatedVideoRenderer:
    def __init__(self, config_path: str | Path):
        self.config = PipelineConfig.from_yaml(config_path)
        self.vehicle_cfg = self.config.section("vehicle")
        self.trajectory_cfg = self.config.section("trajectory")
        self.render_cfg = self.config.section("render")
        self.show_all_vehicle_detections = bool(self.render_cfg.get("show_all_vehicle_detections", True))
        self.show_reference_guides = bool(self.render_cfg.get("show_reference_guides", False))
        self.show_track_trail = bool(self.render_cfg.get("show_track_trail", False))
        self.show_bottom_center = bool(self.render_cfg.get("show_bottom_center", False))

    def _draw_panel(self, frame: np.ndarray, summary: dict, record: dict, frame_no: int, fps: float) -> None:
        panel_h = 280
        panel_w = 530
        overlay = frame.copy()
        cv2.rectangle(overlay, (24, 24), (24 + panel_w, 24 + panel_h), (10, 18, 28), -1)
        cv2.addWeighted(overlay, 0.62, frame, 0.38, 0, frame)
        cv2.rectangle(frame, (24, 24), (24 + panel_w, 24 + panel_h), (120, 180, 255), 2)

        lines = [
            f"Video: {record['video_id']}",
            f"Frame: {frame_no}  Time: {frame_no / max(fps, 1.0):.2f}s",
            f"Vehicle: {record.get('vehicle_class') or 'n/a'} / {record.get('vehicle_type_label') or record.get('vehicle_type') or 'n/a'}",
            f"Approach: {record['approach_state'] or 'n/a'}",
            f"Helmet: {record.get('helmet_status') or 'unknown'}  Rider: {record.get('rider_detected') if record.get('rider_detected') is not None else 'unknown'}",
            f"Plate: {record['plate_text'] or summary.get('final_plate') or 'n/a'}",
            f"Behavior: {summary.get('dominant_behavior') or 'n/a'}",
            f"Phone: {record['phone_prob'] if record['phone_prob'] is not None else 0:.2f}   Smoke: {record['cigarette_prob'] if record['cigarette_prob'] is not None else 0:.2f}",
            f"Fatigue: {record['fatigue_score'] if record['fatigue_score'] is not None else 0:.2f}   Distract: {record['distraction_score'] if record['distraction_score'] is not None else 0:.2f}",
            f"Speed: {record['speed_est_kmh'] if record['speed_est_kmh'] is not None else 0:.1f} km/h",
            f"Trajectory risk: {record['trajectory_risk_score'] if record['trajectory_risk_score'] is not None else 0:.2f}",
            "Flags: " + (", ".join(record["event_flags"]) if record["event_flags"] else "-"),
        ]

        y = 58
        for idx, line in enumerate(lines):
            scale = 0.78 if idx < 2 else 0.68
            cv2.putText(frame, line, (42, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (240, 247, 255), 2, cv2.LINE_AA)
            y += 24

    def _draw_geometry(self, frame: np.ndarray, record: dict, polygon: np.ndarray, centerline: tuple[tuple[int, int], tuple[int, int]], trail: list[tuple[int, int]]) -> None:
        if self.show_reference_guides and polygon.size:
            cv2.polylines(frame, [polygon], isClosed=True, color=(180, 140, 60), thickness=2)
        if self.show_reference_guides:
            cv2.line(frame, centerline[0], centerline[1], (0, 140, 255), 2, cv2.LINE_AA)
        if self.show_track_trail and len(trail) >= 2:
            cv2.polylines(frame, [np.array(trail, dtype=np.int32)], isClosed=False, color=(0, 255, 255), thickness=2)

        all_detections = record.get("vehicle_detections") or []
        if self.show_all_vehicle_detections and all_detections:
            primary_box = _as_int_box(record["vehicle_bbox"])
            for detection in all_detections:
                vehicle_box = _as_int_box(detection.get("bbox"))
                if vehicle_box is None:
                    continue
                class_name = detection.get("class_name") or detection.get("vehicle_type") or "vehicle"
                is_motorcycle = class_name == "motorcycle" or detection.get("vehicle_type") == "motorcycle"
                is_primary = primary_box == vehicle_box
                color = (255, 80, 180) if is_motorcycle else (0, 255, 0)
                thickness = 4 if is_primary else 2
                cv2.rectangle(frame, (vehicle_box[0], vehicle_box[1]), (vehicle_box[2], vehicle_box[3]), color, thickness)
                label_name = detection.get("vehicle_type_label") or str(class_name).title()
                conf = detection.get("confidence")
                helmet_status = detection.get("helmet_status")
                helmet_text = f" {helmet_status}" if helmet_status else ""
                label = f"{label_name}{helmet_text} {conf:.2f}" if isinstance(conf, (float, int)) else f"{label_name}{helmet_text}"
                cv2.putText(frame, label, (vehicle_box[0], max(35, vehicle_box[1] - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.74, color, 2, cv2.LINE_AA)
                rider_box = _as_int_box(detection.get("rider_bbox"))
                if rider_box is not None:
                    cv2.rectangle(frame, (rider_box[0], rider_box[1]), (rider_box[2], rider_box[3]), (255, 180, 40), 2)
                helmet_box = _as_int_box(detection.get("helmet_bbox"))
                if helmet_box is not None:
                    helmet_color = (40, 40, 255) if detection.get("helmet_status") == "no_helmet" else (80, 220, 255)
                    cv2.rectangle(frame, (helmet_box[0], helmet_box[1]), (helmet_box[2], helmet_box[3]), helmet_color, 2)
            return

        vehicle_box = _as_int_box(record["vehicle_bbox"])
        if vehicle_box is not None:
            color = (0, 255, 0)
            if record["approach_state"] == "critical":
                color = (0, 80, 255)
            elif record["approach_state"] == "near":
                color = (0, 220, 255)
            cv2.rectangle(frame, (vehicle_box[0], vehicle_box[1]), (vehicle_box[2], vehicle_box[3]), color, 3)
            vehicle_label = record.get("vehicle_type_label") or record.get("vehicle_class") or "vehicle"
            label = f"{vehicle_label} id={record['track_id']}" if record["track_id"] is not None else vehicle_label
            cv2.putText(frame, label, (vehicle_box[0], max(35, vehicle_box[1] - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)

        plate_box = _as_int_box(record["plate_bbox"])
        if plate_box is not None:
            cv2.rectangle(frame, (plate_box[0], plate_box[1]), (plate_box[2], plate_box[3]), (255, 255, 0), 2)
            if record["plate_text"]:
                cv2.putText(frame, record["plate_text"], (plate_box[0], max(35, plate_box[1] - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (255, 255, 0), 2, cv2.LINE_AA)

        face_box = _as_int_box(record["face_bbox"])
        if face_box is not None:
            cv2.rectangle(frame, (face_box[0], face_box[1]), (face_box[2], face_box[3]), (255, 120, 255), 2)
            hp = record.get("head_pose_yaw_pitch_roll") or [None, None, None]
            hp_text = f"yaw={hp[0]:.1f}" if hp[0] is not None else "face"
            cv2.putText(frame, hp_text, (face_box[0], max(35, face_box[1] - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 120, 255), 2, cv2.LINE_AA)

        bottom_center = _as_int_point(record["bottom_center"])
        if self.show_bottom_center and bottom_center is not None:
            cv2.circle(frame, bottom_center, 7, (80, 255, 80), -1)

    def render(self, video_path: str | Path, json_path: str | Path, output_path: str | Path) -> Path:
        video_path = Path(video_path)
        json_path = Path(json_path)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        payload = json.loads(json_path.read_text(encoding="utf-8"))
        frames = payload["frames"]
        summary = payload["summary"]
        if not frames:
            raise RuntimeError(f"No frame records found in {json_path}")

        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            raise RuntimeError(f"Unable to open video: {video_path}")

        fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        if not writer.isOpened():
            capture.release()
            raise RuntimeError(f"Unable to create annotated video: {output_path}")

        polygon = denormalize_polygon(self.vehicle_cfg.get("approach_polygon", []), width, height)
        start = self.trajectory_cfg.get("centerline", {}).get("start", [0.5, 0.0])
        end = self.trajectory_cfg.get("centerline", {}).get("end", [0.5, 1.0])
        centerline = (
            (int(start[0] * width), int(start[1] * height)),
            (int(end[0] * width), int(end[1] * height)),
        )

        record_idx = 0
        current = frames[0]
        trail: list[tuple[int, int]] = []
        frame_no = 0

        while True:
            ok, frame = capture.read()
            if not ok:
                break

            timestamp_ms = int(capture.get(cv2.CAP_PROP_POS_MSEC))
            while record_idx + 1 < len(frames) and frames[record_idx + 1]["timestamp_ms"] <= timestamp_ms:
                record_idx += 1
                current = frames[record_idx]
                point = _as_int_point(current.get("bottom_center"))
                if point is not None:
                    trail.append(point)
                    if len(trail) > 40:
                        trail = trail[-40:]

            self._draw_geometry(frame, current, polygon, centerline, trail)
            self._draw_panel(frame, summary, current, frame_no, fps)
            writer.write(frame)
            frame_no += 1

        capture.release()
        writer.release()
        return output_path
