"""Aggregate real_test_v1 batch outputs: focal diagnostics, speed sources, corrected speeds, labels."""

import json
import pathlib
import statistics

import cv2

ROOT = pathlib.Path("artifacts/eval/real_test_v1")
SRC = pathlib.Path("test_verisi_5g")

# iPhone 17 1x lens assumption (f_px ~= 2655 at 3840 px width) vs configured
# focal 3263.32 @ 3840: landscape overestimates x1.229 -> correct x0.81;
# portrait (2160 wide) uses 3263.32*(2160/3840)=1835.6 vs true ~2655 -> x1.45.
CORR = {"landscape": 0.81, "portrait": 1.45}


def main() -> None:
    rows = []
    for d in sorted(p for p in ROOT.iterdir() if p.is_dir()):
        name = d.name
        cap = cv2.VideoCapture(str(SRC / (name + ".MOV")))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        orient = "landscape" if w >= h else "portrait"
        corr = CORR[orient]

        sg = json.loads((d / "scene_geometry.json").read_text())
        fe = sg.get("focal_estimate") or {}
        fe_f = fe.get("focal_px")
        fe_w = fe.get("frame_width_px")
        fe_rel = (fe_f / fe_w) if (fe_f and fe_w) else None
        pair_count = (fe.get("meta") or {}).get("pair_count")

        src_counts: dict = {}
        speeds = []
        for line in (d / "speed_metrics.jsonl").read_text().splitlines():
            r = json.loads(line)
            if r.get("valid") and r.get("speed_kmh") is not None:
                s = r.get("speed_source")
                src_counts[s] = src_counts.get(s, 0) + 1
                speeds.append(r["speed_kmh"])
        med = statistics.median(speeds) if speeds else None
        mx = max(speeds) if speeds else None

        labels: dict = {}
        for line in (d / "events.jsonl").read_text().splitlines():
            r = json.loads(line)
            for lab in r.get("derived_labels") or []:
                labels[lab] = labels.get(lab, 0) + 1
        beh = {
            k: v
            for k, v in labels.items()
            if not k.startswith("speed_kmh") and not k.startswith("cabin:")
        }

        rows.append(
            dict(
                name=name, orient=orient, w=w, h=h, corr=corr,
                sg_reason=sg.get("reason"), fe_acc=fe.get("accepted"),
                fe_f=fe_f, fe_rel=fe_rel, pairs=pair_count,
                src=src_counts, med=med, mx=mx, beh=beh,
            )
        )

    for r in rows:
        print(f"{r['name']} [{r['orient']} {r['w']}x{r['h']}] calib_v2={r['sg_reason']}")
        fr = f"{r['fe_rel']:.2f}" if r["fe_rel"] else "-"
        print(f"  auto_focal: accepted={r['fe_acc']} f={r['fe_f']} (f/W={fr}, pairs={r['pairs']})")
        print(f"  speed_src={r['src']}")
        if r["med"] is not None:
            med_c = r["med"] * r["corr"]
            mx_c = r["mx"] * r["corr"]
            print(
                f"  hiz ham: med {r['med']:.1f} / max {r['mx']:.1f}"
                f" -> duzeltilmis (x{r['corr']}): med {med_c:.1f} / max {mx_c:.1f}"
            )
        print(f"  davranis: {r['beh']}")

    print()
    n_pm = sum(1 for r in rows if "plate_metric" in r["src"])
    n_gate = sum(1 for r in rows if any(k and k != "plate_metric" for k in r["src"]))
    print(f"plate_metric kullanan video: {n_pm}/14; gate kullanan: {n_gate}/14")
    print("auto_focal kabul:", sum(1 for r in rows if r["fe_acc"]), "/14")
    fes = sorted(r["fe_rel"] for r in rows if r["fe_rel"])
    if fes:
        print("f/W dagilimi:", " ".join(f"{x:.2f}" for x in fes))


if __name__ == "__main__":
    main()
