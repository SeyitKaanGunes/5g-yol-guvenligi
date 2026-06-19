# 5G & Yapay Zeka ile Akıllı Yol Güvenliği — Çıkarım Paketi

Sabit kamera veya canlı video akışından gelen görüntüler üzerinde araç tespiti ve
takibi, plaka tespiti/OCR, sürücü davranışı (telefon kullanımı, sigara kullanımı,
tehlikeli sürüş) ve araç içi destekleyici sinyalleri (yüz yönü, yorgunluk, kabin
içi nesne, hız/yörünge) tek bir canonical çıkarım hattı altında üreten monolitik
yapay zeka paketidir.

Her kritik olay; zaman damgası, frame, `track_id`, bbox, confidence ve açıklama
etiketleriyle (`events.jsonl` / `evidence.jsonl`) kanıtlanabilir biçimde
kaydedilir; ayrıca görsel kanıt için `annotated.mp4` üretilir.

---

## 1. Kurulum

Python 3.11+ önerilir (geliştirme ortamı 3.14). Sanal ortam içinde:

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate
# Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
```

- **GPU (önerilen):** CUDA uyumlu PyTorch ile çalışır; ağırlıklar GPU'da yüklenir.
- **CPU:** Aynı kod CPU üzerinde de çalışır (daha yavaş); ek ayar gerekmez.

## 2. Model Ağırlıklarının İndirilmesi

Ağırlıklar repoda tutulmaz; Hugging Face üzerinden dağıtılır
([`alperen0420/5g-yol-guvenligi`](https://huggingface.co/alperen0420/5g-yol-guvenligi),
public). `weights_manifest.json` her dosyanın hedef yolunu, boyutunu ve sha256
özetini içerir. Tek komutla indirme ve doğrulama:

```bash
python scripts/manage-weights.py download   # eksik ağırlıkları HF'den çeker
python scripts/manage-weights.py verify     # boyut + sha256 doğrular
```

İndirilen 13 ağırlık (araç, plaka, OCR, telefon, sigara, pose, sürücü yüz çapası,
yüz yönü, yorgunluk, kabin nesnesi/CLIP) `configs/runtime.yaml` içindeki yollara
yerleştirilir.

## 3. Çıkarımın Çalıştırılması

```bash
# Tek video:
python run_inference.py --input video.mp4 --output-dir out/

# Bir klasördeki tüm videolar (her video kendi alt-klasörüne):
python run_inference.py --input videolar/ --output-dir out/
```

Önemli argümanlar:

| Argüman | Varsayılan | Açıklama |
|---|---|---|
| `--input` | (zorunlu) | Video dosyası veya video klasörü |
| `--output-dir` | `out` | Çıktı klasörü |
| `--config` | `configs/runtime.yaml` | Çalışma zamanı yapılandırması (model yolları, eşikler) |
| `--calibration` | `none` | `none`: plaka-metrik hız (kalibrasyon gerektirmez). Sahne kalibrasyonu istenirse `blocking` |
| `--skip-preflight` | kapalı | Ağırlık/bağımlılık ön kontrolünü atlar |

## 4. Çıktılar

Her video için `--output-dir` altında:

| Dosya | İçerik |
|---|---|
| `events.jsonl` | Olay bazlı kararlar: `ts_ms`, `track_id`, `vehicle_bbox`, `plate_text`, `behavior_label`, `derived_labels`, `behavior_conf`, `model_version` |
| `evidence.jsonl` | bbox, confidence, QoD tetik nedeni, destekleyici nesneler, açıklama etiketleri (pre/post) |
| `annotated.mp4` | Araç/plaka/sürücü ROI, davranış etiketleri, hız ve yörünge çizimli görsel kanıt |
| `speed_metrics.jsonl` | Hız/gate durumları (plaka-metrik) |
| `trajectory_metrics.jsonl` | Yörünge destekleyici sinyalleri |
| `fatigue_metrics.jsonl` | Yorgunluk destekleyici sinyalleri |
| `scene_geometry.json` | Hız/yörünge kalibrasyon özeti |

`derived_labels` davranış ihlallerini taşır: `phone_call`, `smoking`,
`dangerous_driving`, ayrıca `cabin_distraction_present`,
`driver_attention_off_center`, `driver_eye_fatigue_risk`,
`seatbelt:present|absent|unknown`, `helmet:present|absent|unknown`,
`speed_kmh:<deger>`.
Telefon ve sigara aynı anda görülebildiği için her ikisi de aynı olayda yer
alabilir.

`dangerous_driving`, araç hızı tehlikeli eşiği (varsayılan ≥ 12 km/h) aşarken
bir pervasızlık işaretiyle birlikte üretilir: **yanal savrukluk (weaving)**,
kabin içi dikkat dağıtıcı, kafa-yönü dışa dönük veya yorgunluk. Telefon/sigara
nesnesi aktifken bu birincil ihlal sayılır ve `dangerous_driving` bastırılır.
Weaving, aracın yanal konumunun (bbox merkezi / bbox genişliği = araç-genişliği
birimi, perspektiften bağımsız) tehlikeli hızda sürekli ve büyük genlikli yön
değiştirmesidir; hız-kapısı düşük-hız park manevrasını eler. Eşikler
`derived_label_rules.weaving` altında ayarlanır.

## 5. Bileşenler

| Görev | Model / Yöntem |
|---|---|
| Araç tespiti | YOLOv8s (COCO) |
| Takip | ByteTrack |
| Plaka tespiti | YOLOv8n plaka dedektörü |
| OCR | PaddleOCR PP-OCRv5 (ONNX) + temporal voting |
| Telefon | YOLO26m nesne dedektörü (sürücü ROI) + pose el-kulak jesti |
| Sigara | Lokal YOLOv8s cigarette dedektörü + pose-ağız ROI |
| Sürücü yüz çapası | InsightFace / SCRFD |
| Pose jest | YOLO11n-pose (el-kulak telefon jesti, ağız ROI sigara) |
| Yüz yönü | SixDRepNet |
| Yorgunluk | MediaPipe Face Landmarker (PERCLOS) |
| Kabin nesnesi | YOLO-World (prompt tabanlı) |
| Hız/yörünge | Plaka-metrik hız (Z = f·W / w_px) + fail-closed gating |
| Tehlikeli sürüş | Hız eşiği (≥12 km/h) + yanal savrukluk (weaving) / dikkat işareti |

## 6. Tasarım İlkeleri

- **Track-öncelikli:** pahalı analiz yalnız aktif/hareketli track üzerinde çalışır.
- **ROI tabanlı:** telefon/sigara tüm araçta değil, sürücü bölgesinde aranır.
- **Çok-kareli karar:** tek-frame yerine hit/window mantığıyla geçici gürültü elenir.
- **Fail-closed hız:** kalibrasyon/güven düşükse hız uydurulmaz; `warming_up` /
  `suppressed_*` durumları kullanılır.
- **Açıklanabilirlik:** her olay frame/zaman/bbox/confidence/etiket ile kanıtlanır.

## 7. Testler

```bash
python -m pytest tests/ -q
```
