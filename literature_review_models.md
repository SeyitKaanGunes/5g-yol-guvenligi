# 5G Smart Road Safety Competition - Initial Model Literature Review

Date: 2026-03-28

## Scope

This note focuses on model families that are directly usable for the competition tasks:

- vehicle / TOGG detection and proximity trigger
- plate detection + OCR
- driver behavior detection: phone, smoking, head pose, fatigue cues
- speed estimation from fixed monocular video
- risky driving / trajectory anomaly
- low-light robustness

The goal is not to list every paper in the area. The goal is to identify a practical starting stack for our data and competition constraints.

## 1. Detector + tracker layer

### YOLOv10

- Paper: [YOLOv10: Real-Time End-to-End Object Detection](https://arxiv.org/abs/2405.14458)
- Why it matters here:
  - very strong speed / accuracy tradeoff
  - good fit for custom classes such as `vehicle`, `plate`, `phone`, `cigarette`
  - practical for real-time use and for a low-res always-on stage
- Readout from the paper:
  - NMS-free end-to-end design
  - strong efficiency gains against earlier YOLO variants and RT-DETR baselines

### RT-DETR

- Paper: [DETRs Beat YOLOs on Real-time Object Detection](https://arxiv.org/abs/2304.08069)
- Why it matters here:
  - strong candidate for the higher-accuracy QoD branch
  - flexible speed tuning by changing decoder depth
  - useful if we push inference to server side after QoD is triggered

### ByteTrack

- Paper: [ByteTrack: Multi-Object Tracking by Associating Every Detection Box](https://arxiv.org/abs/2110.06864)
- Why it matters here:
  - extremely practical for stable vehicle track IDs
  - helps estimate approach, scale growth, and motion consistency
  - ideal for a trigger such as "vehicle approaching -> switch to high-quality analysis"

### Practical recommendation

- Start with `YOLOv10-s + ByteTrack` as the baseline stack.
- Evaluate `RT-DETR + ByteTrack` only for the QoD-triggered high-res pass.
- For this competition, stable tracking matters as much as raw detection AP because QoD activation depends on approach timing.

## 2. Plate detection + OCR

### End-to-end license plate detection / recognition baseline

- Paper: [Towards End-to-End License Plate Detection and Recognition: A Large Dataset and Baseline](https://openaccess.thecvf.com/content_ECCV_2018/papers/Zhenbo_Xu_Towards_End-to-End_License_ECCV_2018_paper.pdf)
- Why it matters here:
  - plate-specific benchmark direction
  - useful reference for how much better plate-specific pipelines can be than generic OCR

### LPRNet

- Paper: [LPRNet: License Plate Recognition via Deep Neural Networks](https://arxiv.org/abs/1806.10447)
- Why it matters here:
  - lightweight and directly aligned with plate reading
  - good candidate for edge deployment
  - easier to fine-tune on Turkish plate format than a large general OCR stack

### ABINet

- Paper: [Read Like Humans: Autonomous, Bidirectional and Iterative Language Modeling for Scene Text Recognition](https://arxiv.org/abs/2103.06495)
- Why it matters here:
  - stronger language modeling than older OCR baselines
  - can recover noisy character predictions on low-quality crops
  - useful when plate crops are blurred or dark

### PARSeq

- Paper: [Scene Text Recognition with Permuted Autoregressive Sequence Models](https://arxiv.org/abs/2207.06966)
- Why it matters here:
  - very strong accuracy / latency / parameter tradeoff
  - robust on irregular or imperfect text crops
  - strong candidate for the high-quality server-side OCR pass

### Practical recommendation

- Use a 2-stage pipeline:
  - plate detector
  - OCR recognizer
- Baseline:
  - detector: custom YOLOv10 head for `plate`
  - OCR: `LPRNet`
- Accuracy branch:
  - detector: stronger high-res detector
  - OCR: `PARSeq` or `ABINet`
- Because Turkish plates have constrained syntax, add format-aware decoding or post-validation after OCR.

## 3. Driver monitoring: phone, smoking, head pose, fatigue cues

### BlazeFace

- Paper: [BlazeFace: Sub-millisecond Neural Face Detection on Mobile GPUs](https://arxiv.org/abs/1907.05047)
- Why it matters here:
  - very fast face ROI extraction
  - strong fit for mobile and near-real-time pipelines
  - ideal as the first stage before landmarks / pose

### Attention Mesh

- Paper: [Attention Mesh: High-fidelity Face Mesh Prediction in Real-time](https://arxiv.org/abs/2006.10962)
- Why it matters here:
  - useful for eye openness, mouth openness, and face geometry
  - supports fatigue cues and head movement analysis

### Hopenet / direct head pose

- Paper: [Fine-Grained Head Pose Estimation Without Keypoints](https://arxiv.org/abs/1710.00925)
- Why it matters here:
  - predicts yaw / pitch / roll directly from image intensities
  - good fit for distraction cues such as sustained off-axis head rotation

### Distracted driver benchmark

- Dataset paper: [Drive&Act: A Multi-Modal Dataset for Fine-Grained Driver Behavior Recognition in Autonomous Vehicles](https://ieeexplore.ieee.org/document/9009583)
- Why it matters here:
  - one of the main references for driver behavior recognition
  - useful as a taxonomy and as a pretraining direction

### PoseViNet

- Paper: [PoseViNet: Distracted Driver Action Recognition Framework Using Multi-View Pose Estimation and Vision Transformer](https://arxiv.org/abs/2312.14577)
- Why it matters here:
  - strong reference for distraction recognition beyond plain object detection
  - useful if we later add a temporal action branch

### Small-object distracted behavior detector

- Paper: [Driver Attention Detection Based on Improved YOLOv5](https://www.mdpi.com/2076-3417/13/11/6645)
- Why it matters here:
  - directly targets smoking, phone use, and fatigue cues
  - especially relevant because it discusses small target detection for cigarettes and phones

### Lightweight distracted driving detector

- Paper: [Distracted Driving Behavior Detection Algorithm Based on Lightweight StarDL-YOLO](https://www.mdpi.com/2079-9292/13/16/3216)
- Why it matters here:
  - focuses on real-time distracted driving detection
  - explicitly tests across lighting conditions and viewpoints

### Manual distraction via hand + ear reasoning

- Paper: [Detection of driver manual distraction via image-based hand and ear recognition](https://www.sciencedirect.com/science/article/abs/pii/S0001457519309029)
- Why it matters here:
  - useful design clue for phone-call detection
  - the hand-to-ear relation is a practical feature in our scenario too

### Practical recommendation

- Use a hybrid cockpit branch instead of one monolithic action model:
  - face detector
  - landmarks / mesh
  - head pose
  - object detector for `phone` and `cigarette`
  - simple spatial heuristics such as `hand near ear`, `hand near mouth`, `long off-road gaze`
- Why hybrid is better for our current data:
  - fixed camera
  - limited number of labeled videos
  - smoking and phone are small-object problems
  - explainability is better for the jury

## 4. Speed estimation from fixed monocular video

### Classical deep-vision + geometry workflow

- Paper: [Accurate Vehicle Speed Estimation from Monocular Camera Footage](https://isprs-annals.copernicus.org/articles/V-2-2020/419/2020/isprs-annals-V-2-2020-419-2020.html)
- Why it matters here:
  - very close to our setting: fixed monocular camera
  - uses detector + tracker + homography
  - practical and reproducible with limited data

### Robust automatic calibration + speed estimation

- Paper: [Robust Automatic Monocular Vehicle Speed Estimation for Traffic Surveillance](https://openaccess.thecvf.com/content/ICCV2021/papers/Revaud_Robust_Automatic_Monocular_Vehicle_Speed_Estimation_for_Traffic_Surveillance_ICCV_2021_paper.pdf)
- Why it matters here:
  - stronger research reference for automatic monocular speed estimation
  - useful if we want a more ambitious calibration story in the report

### Newer applied monocular method

- Paper: [Vehicle speed measurement method using monocular cameras](https://www.nature.com/articles/s41598-025-87077-6)
- Why it matters here:
  - more recent reference
  - combines YOLOv7 + DeepSORT with a 2D positioning model

### Practical recommendation

- For this competition, prefer `tracking + geometry + calibration` over pure end-to-end speed regression.
- Reason:
  - only a few provided videos
  - likely limited speed labels
  - geometry-based estimation is easier to justify in the report and demo

## 5. Risky driving / trajectory anomaly

### Surveillance risky driving benchmark

- Paper: [Towards Efficient Risky Driving Detection: A Benchmark and a Semi-Supervised Model](https://www.mdpi.com/1424-8220/24/5/1386)
- Why it matters here:
  - directly aligned with traffic-monitoring style risky driving detection
  - useful if later we receive more diverse examples than the current 3 clips

### Trajectory anomaly direction

- Paper: [Vehicle Trajectory Anomaly Detection Method Based on Trajectory Representation and Clustering](https://ieeexplore.ieee.org/document/10709764/)
- Why it matters here:
  - useful reference for trajectory-based abnormality reasoning
  - relevant if we model path deviation instead of only per-frame driver state

### Practical recommendation

- For the current three videos, do not start with a heavy anomaly model.
- First use deterministic features:
  - lane / centerline deviation
  - track smoothness
  - heading angle drift
  - lateral offset over time
- If more labeled risky-driving clips arrive, then add a learned trajectory anomaly branch.

## 6. Low-light robustness

The supplied videos are dark indoor footage. This matters for plate OCR, face landmarks, and cigarette detection.

### Zero-DCE

- Paper: [Zero-Reference Deep Curve Estimation for Low-Light Image Enhancement](https://arxiv.org/abs/2001.06826)
- Why it matters here:
  - lightweight enhancement option
  - no paired low-light training data required

### Retinexformer

- Paper: [Retinexformer: One-stage Retinex-based Transformer for Low-light Image Enhancement](https://arxiv.org/abs/2303.06705)
- Why it matters here:
  - stronger modern enhancement option
  - the paper explicitly discusses gains for low-light object detection

### Practical recommendation

- Do not enhance every frame by default.
- Benchmark three modes:
  - raw frame
  - full-frame enhancement
  - ROI-only enhancement for plate / face crops
- Enhancement can help OCR and face analysis, but it can also hallucinate edges and hurt detector stability.

## 7. Suggested first shortlist

### Fast baseline to build first

- detector: `YOLOv10-s`
- tracker: `ByteTrack`
- face ROI: `BlazeFace`
- face geometry: `Attention Mesh`
- head pose: `Hopenet` style direct pose model
- plate OCR: `LPRNet`
- speed: `homography + tracked bottom-center point`
- risky driving: rule-based lateral deviation score

### Higher-accuracy QoD branch

- detector: `RT-DETR` or a heavier YOLOv10 variant
- OCR: `PARSeq` or `ABINet`
- low-light enhancement: `Retinexformer` on selected ROIs only
- driver behavior: domain-specific detector for `phone` / `cigarette` + temporal smoothing

## 8. What this means for our competition strategy

The current data suggests this should be designed as a staged system:

1. Low-cost always-on stage
- detect vehicle
- track approach
- estimate whether the car is entering the critical zone

2. QoD trigger stage
- once TOGG is sufficiently close, request higher-quality network conditions

3. High-detail analysis stage
- plate crop + OCR
- driver face crop + landmarks + head pose
- phone / cigarette detection
- speed estimation refinement

This staged design is not only technically sound, it is also very aligned with the competition scoring logic because it ties AI performance directly to Quality on Demand activation.

## 9. Most important takeaway

For our current dataset, the best engineering path is not a single giant model.

The strongest starting point is a modular system:

- detector + tracker for vehicle and approach
- dedicated plate OCR branch
- dedicated cockpit branch for face / head pose / phone / cigarette
- geometric speed estimation
- optional low-light enhancement on demand

That stack is easier to train, easier to explain in the report, easier to demo, and more realistic for mobile + 5G QoD integration.
