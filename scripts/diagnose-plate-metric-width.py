"""Diagnose the plate-metric width discrepancy between the runtime (YOLO seed)
and the standalone module (classic-detector seed) on the same frames.

For each sampled frame of a video we pick the dominant vehicle box, then measure
the refined plate width two ways:
  A) YOLO plate box (runtime path) -> seed quad -> refine_quad_gradient
  B) classic find_plate_quad (standalone path) -> quad -> refine_quad_gradient
and report both widths and the resulting depth Z = f*W/w_px, plus the
sliding-window speed each width series implies. This isolates whether the seed
source explains the ~1.5x speed gap.
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np

from _bootstrap import bootstrap

bootstrap()

import cv2  # noqa: E402

from pipeline.runtime.offline_runner import RuntimeModelCache  # noqa: E402
from pipeline.runtime.components import BoundingBox  # noqa: E402
from pipeline.runtime.plate_metric_speed import (  # noqa: E402
    order_quad,
    refine_quad_gradient,
    quad_metrics,
    ray_position,
    smooth_positions,
    sliding_speeds,
)

FOCAL_PX = 3263.32
PLATE_W_M = 0.520


def _load_standalone():
    path = Path("speed_module_v1_autolens/speed_module/scripts/plate_metric_speed.py")
    import sys
    spec = importlib.util.spec_from_file_location("standalone_plate_metric", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["standalone_plate_metric"] = mod  # needed for slots dataclasses
    spec.loader.exec_module(mod)
    return mod


def _dominant_vehicle(detections, frame_shape):
    best = None
    best_area = 0.0
    for det in detections:
        b = det.vehicle_bbox
        area = (b.x_max - b.x_min) * (b.y_max - b.y_min)
        if area > best_area:
            best_area = area
            best = b
    return best


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="video_3.mp4")
    parser.add_argument("--config", default="configs/runtime.yaml")
    parser.add_argument("--sample-every", type=int, default=3)
    parser.add_argument("--max-frames", type=int, default=400)
    args = parser.parse_args()

    standalone = _load_standalone()
    cache = RuntimeModelCache(project_root=Path.cwd(), config_path=Path(args.config))
    bundle = cache.get_bundle(Path(args.config))
    vehicle_detector = bundle.vehicle_detector
    plate_detector = bundle.plate_detector
    low_w, low_h = 1280, 720

    cap = cv2.VideoCapture(args.input)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_index = 0
    rows = []  # (t_s, widthA, widthB, posA, posB)
    while True:
        if not cap.grab():
            break
        frame_index += 1
        if frame_index % args.sample_every != 0:
            continue
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        if frame_index > args.max_frames:
            break
        source = frame
        low = cv2.resize(frame, (low_w, low_h), interpolation=cv2.INTER_AREA)
        dets = vehicle_detector.predict(low)
        vb_low = _dominant_vehicle(dets, low.shape)
        if vb_low is None:
            continue
        sx = source.shape[1] / low.shape[1]
        sy = source.shape[0] / low.shape[0]
        vb = BoundingBox(
            x_min=int(vb_low.x_min * sx), y_min=int(vb_low.y_min * sy),
            x_max=int(vb_low.x_max * sx), y_max=int(vb_low.y_max * sy),
        )
        t_s = (frame_index - 1) / fps
        principal = np.array([source.shape[1] * 0.5, source.shape[0] * 0.5])

        # A) YOLO seed (raw box width + refined width)
        widthA = posA = wbox = None
        plate = plate_detector.predict_vehicle(source, vb)
        if plate is not None:
            pb = plate.bbox
            wbox = float(pb.x_max - pb.x_min)
            seed = order_quad(np.array(
                [[pb.x_min, pb.y_min], [pb.x_max, pb.y_min], [pb.x_max, pb.y_max], [pb.x_min, pb.y_max]],
                dtype=np.float64))
            ref = refine_quad_gradient(source, seed)
            if ref is not None:
                widthA, _ = quad_metrics(ref)
                posA = ray_position(ref.mean(axis=0), widthA, FOCAL_PX, principal, PLATE_W_M)

        # B) classic seed
        widthB = posB = None
        found = standalone.find_plate_quad(source, np.array([vb.x_min, vb.y_min, vb.x_max, vb.y_max], dtype=np.float64), 46.0)
        if found is not None:
            ref2 = refine_quad_gradient(source, found["quad"])
            if ref2 is not None:
                widthB, _ = quad_metrics(ref2)
                posB = ray_position(ref2.mean(axis=0), widthB, FOCAL_PX, principal, PLATE_W_M)

        if widthA is not None or widthB is not None:
            rows.append((t_s, widthA, widthB, posA, posB, wbox))
    cap.release()

    print(f"frames with a measurement: {len(rows)}")
    print("t_s    yolo_box  yolo_ref  classic_ref")
    for t, a, b, _pa, _pb, wb in rows[:18]:
        print(f"{t:5.2f}  {('%.1f'%wb) if wb else '  -  ':>7}  {('%.1f'%a) if a else '  -  ':>7}  {('%.1f'%b) if b else '  -  ':>8}")
    pairs = [(a, b) for _t, a, b, _pa, _pb, _wb in rows if a is not None and b is not None]
    if pairs:
        a = np.array([p[0] for p in pairs]); b = np.array([p[1] for p in pairs])
        print(f"co-occurring frames: {len(pairs)}")
        print(f"YOLO-refined width  : median {np.median(a):.1f} px")
        print(f"classic-refined width: median {np.median(b):.1f} px")
        print(f"width ratio classic/YOLO: median {np.median(b/a):.3f}  (=> speed inflation factor)")
    boxw = [wb for _t, a, _b, _pa, _pb, wb in rows if wb is not None and a is not None]
    refw = [a for _t, a, _b, _pa, _pb, wb in rows if wb is not None and a is not None]
    if boxw:
        print(f"YOLO raw-box vs YOLO-refined width: median box {np.median(boxw):.1f}  refined {np.median(refw):.1f}  refined/box {np.median(np.array(refw)/np.array(boxw)):.3f}")

    def speed_profile(which, z_only):
        sel = []
        for t, a, b, pa, pb, _wb in rows:
            p = pa if which == 0 else pb
            if p is None:
                continue
            pp = np.array([0.0, 0.0, p[2]]) if z_only else p
            sel.append((t, pp))
        if len(sel) < 8:
            return None
        ts = np.array([t for t, _p in sel]); ps = np.array([_p for _t, _p in sel])
        sm = smooth_positions(ts, ps)
        w = sliding_speeds(ts, sm, 0.6)
        if not w:
            return None
        return w

    for which, name in [(0, "YOLO"), (1, "classic")]:
        full = speed_profile(which, z_only=False)
        zonly = speed_profile(which, z_only=True)
        if full:
            sp = np.array([r["speed_kmh"] for r in full])
            print(f"\n[{name}] 3D speed: median {np.median(sp):.1f}  max {np.max(sp):.1f}  ({len(full)} win)")
            print(f"   profile t/kmh:", [(r["t_center_s"], r["speed_kmh"]) for r in full[::2]])
        if zonly:
            spz = np.array([r["speed_kmh"] for r in zonly])
            print(f"[{name}] Z-only speed: median {np.median(spz):.1f}  max {np.max(spz):.1f}")


if __name__ == "__main__":
    main()
