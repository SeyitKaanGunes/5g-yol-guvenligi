"""Pinpoint WHY refine_quad_gradient rejects the YOLO-seeded plate quad.

Replicates the internal steps of refine_quad_gradient with instrumentation so we
can see, per frame, which gate fails: left-edge snap, right-edge snap, the
corner-movement gate (max corner shift > max(10, 0.17*w)), or the aspect gate
(new_w/new_h outside [3.4, 6.6]).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from _bootstrap import bootstrap

bootstrap()

import cv2  # noqa: E402

from pipeline.runtime.offline_runner import RuntimeModelCache  # noqa: E402
from pipeline.runtime.components import BoundingBox  # noqa: E402
from pipeline.runtime.plate_metric_speed import (  # noqa: E402
    order_quad, quad_metrics, unit, snap_left_edge_blue_band, snap_edge_line, intersect_two_lines,
    oriented_seed_from_box, refine_quad_gradient,
)


def refine_reason(frame, quad):
    blue = frame[:, :, 0].astype(np.float64)
    width_px, _ = quad_metrics(quad)
    tl, tr, br, bl = quad
    left_line = snap_left_edge_blue_band(frame, quad)
    left_src = "blue_band"
    if left_line is None:
        edge_dir = unit(tl - bl)
        outward = np.array([edge_dir[1], -edge_dir[0]])
        if float(outward @ (quad.mean(axis=0) - (tl + bl) * 0.5)) > 0:
            outward = -outward
        left_line = snap_edge_line(blue, bl, tl, outward, max(6.0, 0.13 * width_px), pick="outermost")
        left_src = "fallback_drop"
    if left_line is None:
        return f"LEFT_FAIL (w={width_px:.0f})"
    edge_dir = unit(br - tr)
    outward = np.array([-edge_dir[1], edge_dir[0]])
    if float(outward @ (np.array([1.0, 0.0]))) < 0:
        outward = -outward
    right_line = snap_edge_line(blue, tr, br, outward, max(5.0, 0.06 * width_px), pick="innermost")
    if right_line is None:
        return f"RIGHT_FAIL (w={width_px:.0f}, left={left_src})"
    top_line = np.cross([tl[0], tl[1], 1.0], [tr[0], tr[1], 1.0]); top_line /= max(np.linalg.norm(top_line[:2]), 1e-12)
    bottom_line = np.cross([br[0], br[1], 1.0], [bl[0], bl[1], 1.0]); bottom_line /= max(np.linalg.norm(bottom_line[:2]), 1e-12)
    corners = [
        intersect_two_lines(left_line, top_line), intersect_two_lines(top_line, right_line),
        intersect_two_lines(right_line, bottom_line), intersect_two_lines(bottom_line, left_line),
    ]
    if any(c is None for c in corners):
        return "INTERSECT_FAIL"
    refined = np.asarray(corners, dtype=np.float64)
    move = float(np.max(np.linalg.norm(refined - quad, axis=1)))
    thr = max(10.0, 0.17 * width_px)
    new_w, new_h = quad_metrics(refined)
    aspect = new_w / max(new_h, 1e-6)
    status = "OK"
    if move > thr:
        status = "REJECT_CORNER_MOVE"
    elif new_h <= 2.0 or not 3.4 <= aspect <= 6.6:
        status = "REJECT_ASPECT"
    return f"{status} w={width_px:.0f} refined_w={new_w:.0f} h={new_h:.0f} aspect={aspect:.2f} move={move:.1f}/thr={thr:.1f} left={left_src}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="video_1.mp4")
    parser.add_argument("--config", default="configs/runtime.yaml")
    parser.add_argument("--n", type=int, default=8)
    args = parser.parse_args()
    cache = RuntimeModelCache(project_root=Path.cwd(), config_path=Path(args.config))
    bundle = cache.get_bundle(Path(args.config))
    cap = cv2.VideoCapture(args.input)
    fi = 0
    shown = 0
    while shown < args.n:
        if not cap.grab():
            break
        fi += 1
        if fi % 3 != 0:
            continue
        ok, frame = cap.read()
        if not ok:
            break
        low = cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_AREA)
        dets = bundle.vehicle_detector.predict(low)
        if not dets:
            continue
        vb = max(dets, key=lambda d: (d.vehicle_bbox.x_max-d.vehicle_bbox.x_min)*(d.vehicle_bbox.y_max-d.vehicle_bbox.y_min)).vehicle_bbox
        sx, sy = frame.shape[1]/low.shape[1], frame.shape[0]/low.shape[0]
        vbs = BoundingBox(x_min=int(vb.x_min*sx), y_min=int(vb.y_min*sy), x_max=int(vb.x_max*sx), y_max=int(vb.y_max*sy))
        plate = bundle.plate_detector.predict_vehicle(frame, vbs)
        if plate is None:
            continue
        pb = plate.bbox
        seed = order_quad(np.array([[pb.x_min, pb.y_min], [pb.x_max, pb.y_min], [pb.x_max, pb.y_max], [pb.x_min, pb.y_max]], dtype=np.float64))
        bw, bh = pb.x_max-pb.x_min, pb.y_max-pb.y_min
        xyxy = (pb.x_min, pb.y_min, pb.x_max, pb.y_max)
        oriented = oriented_seed_from_box(frame, xyxy)
        if oriented is not None:
            ow, oh = quad_metrics(oriented)
            oref = refine_quad_gradient(frame, oriented)
            if oref is not None:
                rw, _ = quad_metrics(oref)
                ofix = f"ORIENTED_REFINE_OK refined_w={rw:.0f}"
            else:
                ofix = f"oriented(w={ow:.0f} aspect={ow/max(oh,1):.2f}) but refine_FAIL"
        else:
            ofix = "oriented_NONE"
        print(f"f{fi:3d} yolo {bw}x{bh}(a={bw/max(bh,1):.2f})  axis:{refine_reason(frame, seed).split(' ')[0]}  =>  {ofix}")
        shown += 1
    cap.release()


if __name__ == "__main__":
    main()
