# 5G & Yapay Zeka ile Akıllı Yol Güvenliği Yarışması Ön Rapor İçerik Taslağı

Bu dosya, resmi Ön Tasarım Raporu şablonundaki başlıkları birebir koruyarak hazırlanmış teknik ana metindir. Amaç, bu Markdown içeriğini daha sonra resmi rapor diline, kısaltılmış sayfa sınırına ve biçim şartlarına uygun DOCX/PDF rapora dönüştürürken ek araştırma gerektirmeyecek kadar ayrıntılı bir çalışma zemini üretmektir.

Bu metin hazırlanırken aşağıdaki ana kaynaklar birlikte dikkate alınmıştır:

- `master_context.md`
- yarışma şartnamesi PDF
- ÖTR şablonu DOCX
- repo içindeki canonical runtime kodu ve benchmark/profiling artefaktları
- `deep-model-research-report.md`
- `deep-data-research-report.md`
- `cig_model_log.txt`

Önemli sınırlar:

- Mobil uygulama tarafı başka ekip üyesi tarafından geliştirildiği için bu metinde uygulama ekranları ve istemci implementasyonu tamamlanmış kabul edilmemiştir.
- Buna rağmen rapor bütünlüğü bozulmaması için mobil tarafa yönelik arayüz sözleşmesi, çıktı biçimleri ve entegrasyon placeholder'ları bırakılmıştır.
- Quality on Demand ve Number Verification API erişimi henüz yarışma ekibi tarafından sağlanmadığı için bu bölümde canlı entegrasyon yerine karar mantığı, tetik kuralları ve entegrasyon planı anlatılmıştır.

---

## 1. PROJE ÖZETİ (5 PUAN)

Bu proje, yol kenarı kamerasından alınan canlı veya çevrimdışı video akışı üzerinde araç, plaka, sürücü davranışı ve araç içi dikkat dağıtıcı unsurları tespit eden, kritik anlarda 5G ağ kaynaklarını olay-temelli biçimde daha verimli kullanmayı hedefleyen bir akıllı yol güvenliği çözümüdür. Sistem, yalnızca “araç var/yok” tespiti yapan bir yapı değildir; bunun yerine tek bir araç geçişini plaka tanıma, sürücü davranışı, sürücü dikkat yönü, yorgunluk riski, araç içi nesne varlığı ve supporting hız/yörünge bilgisi ile birlikte değerlendiren çok katmanlı bir karar hattı kurmaktadır.

Çözümün temel fikri, standart akışta düşük maliyetli fakat yeterince güvenilir bir canonical inference hattı çalıştırmak, yalnızca kritik ya da belirsiz anlarda daha yüksek kalite ve daha sık doğrulama gerektiren işlemleri tetiklemektir. Bu yaklaşım, şartnamede vurgulanan “5G ağ kaynağını sürekli açık tutmak yerine yalnızca ihtiyaç olduğunda artırmak” ilkesine doğrudan karşılık gelmektedir. Mevcut aşamada ağ API'leri final sonrası erişime açılacağı için, bu raporda QoD entegrasyonu tasarım, tetik mantığı ve ölçüm planı seviyesinde ele alınmıştır.

Proje kapsamında şu an canonical olarak desteklenen ana tespitler şunlardır:

- plaka ve plaka metni
- sürüş sırasında sigara kullanımı
- sürüş sırasında telefon kullanımı
- araç içi dikkat dağıtıcı nesne varlığı
- sürücü bakış/dikkat yönü sapması
- sürücü yorgunluk riski
- supporting/debug amaçlı araç hızı ve yörüngesi
- bu sinyallerden türetilen `dangerous_driving` etiketi

Elde edilen mevcut sonuçlar, yarışma tarafından sağlanan üç örnek videoda senaryo-temelli beklenen davranışlarla uyumludur. Güncel canonical profil çıktısına göre sistem, kaliteyi koruyarak üç video toplamında `121.169s` işlem süresine ulaşmış, `video_1` için `smoking`, `video_2` için `phone_call`, `video_3` için `dangerous_driving` ve yaklaşık `17.8 km/h` supporting speed bandını korumuştur.

Görsel eklenecek: Tüm sistemin genel mimarisini özetleyen blok şema, kamera akışından AI sunucusuna ve mobil çıktıya giden zincir.

Bu bölüm için ana atıflar:

- `master_context.md`
- `PIPELINE.md`
- `artifacts/eval/full_pipeline_profile_optimized_v5/timing_report.json`

---

## 2. TAKIM ŞEMASI

Bu bölüm resmi raporda kişisel veri içermeyecek biçimde doldurulmalıdır. Aşağıdaki tablo, mevcut iş paylaşımını kişisel bilgi vermeden temsil etmek üzere hazırlanmış bir taslak şemadır. Gerçek rapor hazırlanırken yalnızca rol ve sorumluluklar korunmalı, isim/telefon/e-posta/T.C. bilgisi eklenmemelidir.

| No | Takımdaki Görevi | Eğitim Seviyesi | Sınıf | Üye Rolü |
| --- | --- | --- | --- | --- |
| 1 | Takım koordinasyonu, rapor ve yarışma iletişimi | Doldurulacak | Doldurulacak | Kaptan |
| 2 | Yapay zeka modelleme, eğitim ve benchmark yönetimi | Doldurulacak | Doldurulacak | Üye |
| 3 | Canonical runtime, inference optimizasyonu ve kanıt paketi | Doldurulacak | Doldurulacak | Üye |
| 4 | Mobil uygulama, istemci arayüzleri ve kullanıcı akışı | Doldurulacak | Doldurulacak | Üye |
| 5 | 5G API entegrasyonu, backend-servis akışı ve test | Doldurulacak | Doldurulacak | Üye |
| 6 | Akademik danışman veya teknik danışman | Doldurulacak | Doldurulacak | Danışman |

Takım yapısı önerilirken aşağıdaki disiplinlerin birlikte temsil edilmesi hedeflenmiştir:

- bilgisayarlı görü ve model eğitimi
- gerçek zamanlı inference ve backend sistemi
- mobil istemci ve kullanıcı deneyimi
- ağ/API entegrasyonu
- teknik raporlama ve sistem doğrulama

Not:

- Bu tabloda kişisel veri kullanılmamalıdır.
- Final raporunda üyelerin isimleri değil, görev ve rol ayrımı öne çıkarılmalıdır.

---

## 3. SİSTEM ÖN TASARIMI (55 PUAN)

Bu bölümde önerilen sistem, yarışma şartnamesindeki “canlı video akışı + yapay zeka analizi + 5G API tetikleme + sonuç gösterimi” zincirini karşılayacak şekilde kurgulanmıştır. Uygulamanın gerçek kullanıcı arayüzü başka ekip üyesi tarafından tamamlanacak olsa da, sistemin veri akışı ve karar mantığı bu raporda yeterince ayrıntılı olarak tanımlanmıştır.

### 3.1. Genel Sistem Mimarisi ve Veri Akış Şeması (15 Puan)

Önerilen sistem dört ana katmandan oluşmaktadır:

1. görüntü alım katmanı
2. inference ve karar verme katmanı
3. ağ kalite kontrol katmanı
4. istemci sunum katmanı

Bu çözümde yol kenarındaki veya araca bakan kamera akışı sunucu tarafındaki inference hattına iletilir. Sunucu tarafında çalışan canonical runtime, her araç için takip, plaka tespiti, OCR, sürücü davranışı, araç içi nesneler, dikkat yönü, yorgunluk riski ve supporting speed/trajectory bilgisini üretir. Eğer olay belirsizliği veya kritik risk seviyesi yükselirse, sistem QoD tetikleyici koşullarını değerlendirir. API erişimi sağlandığında bu koşullar üzerinden ağdan geçici olarak daha yüksek kalite talep edilecek ve kısa süreli post-QoD yeniden doğrulama çalıştırılacaktır.

Sistem veri akışı özetle şu şekildedir:

1. kamera akışı alınır
2. düşük maliyetli canonical inference hattı sampled frame'lerde çalışır
3. `vehicle_detector + tracker` ile aktif hareketli araçlar seçilir
4. seçilen araçlar için:
   - `plate_detector + OCR`
   - `phone_detector`
   - `local smoking detector`
   - `face anchor`
   - destekleyici cadence ile `face orientation`, `fatigue`, `cabin object`
   - supporting/debug olarak `speed/trajectory`
5. karar katmanı bu sinyalleri birleştirir ve `behavior_label`, `derived_labels`, `explanation_tags` üretir
6. gerekirse QoD talebi için trigger nedeni hazırlanır
7. final durumda istemciye olay özeti ve evidence çıktıları döner

Canonical mimarinin temel tasarım ilkeleri şunlardır:

- tek canonical code path kullanılır, eski davranışlarla uyumluluk katmanı taşınmaz
- belirsiz durumda fail-closed davranılır; güvenilmez hız veya risk skoru uydurulmaz
- doğrudan davranış kanıtı bulunan sınıflar önceliklidir
- supporting sinyaller davranış etiketini körlemesine ezmez, yalnızca karar kalitesini zenginleştirir
- açıklanabilirlik için annotated video, `events.jsonl`, `evidence.jsonl` ve yan metrik dosyaları üretilir

Mevcut canonical runtime şu karar katmanlarını kullanmaktadır:

| Katman | Görev | Çıktı |
| --- | --- | --- |
| Tracking katmanı | hareketli aracı seçmek | `track_id`, `vehicle_bbox` |
| Plate/OCR katmanı | plaka ve metin üretmek | `plate_bbox`, `plate_text`, `ocr_conf` |
| Direct behavior katmanı | telefon/sigara tespiti | `phone_call`, `smoking`, `normal` |
| Supporting katman | dikkat yönü, yorgunluk, kabin unsuru, hız | `derived_labels`, `explanation_tags` |
| QoD tetikleyici | kritik/belirsiz anı seçmek | `qod_trigger_reason`, post-QoD planı |

QoD açısından sistemin planlanan davranışı şöyledir:

- normal durumda standart kalite ve mevcut cadence ile çalışılır
- eğer `borderline_behavior`, `low_plate_conf`, `small_plate`, `ocr_instability` veya `high_blur` gibi durumlar oluşursa, sistem QoD talebine uygun bir olay üretir
- gerçek API verildiğinde bu tetik bir Quality on Demand çağrısına dönüşecektir
- bu çağrı sonrası aynı araç için daha yüksek kalite burst akış ve yeniden doğrulama yapılacaktır

Bu rapor aşamasında canlı QoD çağrısı yapılamamasının nedeni, API erişiminin yarışma tarafından ikinci aşama/final aşamada sağlanacak olmasıdır. Buna rağmen karar mantığı, tetik nedenleri ve metrikleri canonical runtime içinde tasarlanmış durumdadır.

Mobil tarafa sunulacak çekirdek çıktı sözleşmesi:

- `track_id`
- `vehicle_bbox`
- `plate_text`
- `behavior_label`
- `derived_labels`
- `qod_state`
- `qod_trigger_reason`
- `explanation_tags`

Görsel eklenecek: Genel veri akış şeması, kamera -> inference -> QoD tetik -> post-QoD -> mobil çıktı.

Görsel eklenecek: Canonical runtime içinde üretilen `events.jsonl`, `evidence.jsonl` ve annotated video arasındaki ilişkiyi gösteren şema.

Bu bölüm için ana atıflar:

- `master_context.md`
- `PIPELINE.md`
- `src/pipeline/runtime/offline_runner.py`
- `configs/runtime.yaml`
- `artifacts/eval/full_pipeline_profile_optimized_v5/timing_report.json`

### 3.2. Yapay Zeka Modeli ve Çıkarım Tasarımı (20 Puan)

Bu projede benimsenen yaklaşım, her hedef için ayrı uzmanlaşmış model veya karar katmanı kullanmak ve bunları tek bir inference zincirinde birleştirmektir. Bunun nedeni, şartnamedeki hedeflerin tek bir genel modelle açıklanamayacak kadar farklı doğalara sahip olmasıdır. Plaka okuma, sürücü davranışı, araç içi nesne tespiti, bakış yönü, yorgunluk ve supporting hız bilgisi farklı hata modlarına sahiptir; bu nedenle tek model yerine görev-bazlı mimari tercih edilmiştir.

#### 3.2.1 Görev Bazlı Model Tablosu

| Görev | Model / Yöntem | Tür | Kullanım Biçimi | Durum |
| --- | --- | --- | --- | --- |
| Araç tespiti | `YOLOv8s` | hazır detector | hot path | canonical |
| Takip | `ByteTrack` | tracker | hot path | canonical |
| Plaka tespiti | `license_plate_yolov8n` | hazır detector | hot path + plate lock | canonical |
| OCR | `PaddleOCR ONNX` | OCR | hot path + adaptive cadence | canonical |
| Sürücü yüz anchor | `InsightFace SCRFD` (`buffalo_l/det_10g`) | hazır detector | driver ROI kurma | canonical |
| Telefon tespiti | `YOLO26m` | hazır detector | direct behavior evidence | canonical |
| Sigara tespiti | lokal fine-tuned `YOLOv8s` | özel eğitimli detector | direct behavior evidence | canonical |
| Araç içi nesne | `YOLO-World` prompt tabanlı | hazır prompt detector | supporting object evidence | canonical |
| Yüz yönü | `SixDRepNet` | hazır pose model | supporting | canonical |
| Yorgunluk | `MediaPipe Face Landmarker` | hazır landmark modeli | supporting | canonical |
| Hız/yörünge | `SceneCalibrationV2 + gate-based speed` | geometri + kural tabanlı | supporting/debug | canonical |
| Dangerous driving | türetilmiş kural | multi-signal fusion | `derived_labels` | canonical |

##### Kullanılan Canonical Modellerin Tam Adları, Artefaktları ve Teknik Kaynakları

Aşağıdaki tablo, yalnız “hangi model kullanıldı” bilgisini değil; o modelin repo içindeki tam artefaktını, model ailesini, bu modele gelmeden önce hangi literatür ve alternatiflerin incelendiğini ve seçimin hangi benchmark/ölçüm üzerinden yapıldığını da açıkça bağlamaktadır. Bu alt bölümün amacı, final rapora geçildiğinde “seçilen model neydi, tam dosya adı neydi, hangi benchmark ile savunuldu?” sorusunu ek araştırma yapmadan cevaplayabilmektir.

| Görev | Canonical model / exact artefact | Tam model adı / teknik kaynak | Değerlendirilen literatür ve alternatifler | Seçim gerekçesi ve ilgili benchmark |
| --- | --- | --- | --- | --- |
| Araç tespiti | `yolov8s.pt` | Ultralytics `YOLOv8s` detector | `RTMDet`, `PP-YOLOE-SOD`, `RT-DETR`, `YOLO-NAS`, `YOLOv8/YOLO11` aileleri önce literatür düzeyinde incelenmiştir; bkz. `deep-model-research-report.md` | Mevcut repo hattı, eğitim maliyeti ve hot-path kararlılığı nedeniyle canonical detector olarak tutuldu; final runtime süresi `artifacts/eval/full_pipeline_profile_optimized_v5/timing_report.json` içinde doğrulandı |
| Takip | ByteTrack backend | `ByteTrack: Multi-Object Tracking by Associating Every Detection Box` çizgisi | `BoT-SORT`, `OC-SORT`, `DeepSORT` alternatifleri incelendi; bkz. `deep-model-research-report.md` | Track kararlılığı ve pratik entegrasyon maliyeti en dengeli seçenek olarak korundu; canonical runtime `tracker_backend=bytetrack` |
| Plaka tespiti | `artifacts/models/plate_detector/ready/license_plate_yolov8n.pt` | YOLOv8n tabanlı plaka detector artefaktı | Küçük nesne için `RTMDet`, `PP-YOLOE-SOD`, `RT-DETR` adayları literatürde daha güçlü adaylar olarak notlandı; bkz. `deep-model-research-report.md` | Mevcut aşamada çalışan artefakt ve OCR lock mekanizması ile birlikte yeterli çıktı üretti; dominant text `34TC8532` canonical profilde korundu |
| OCR | `artifacts/models/ocr/paddle/ch_PP-OCRv5_server_det.onnx` + `artifacts/models/ocr/paddle/ch_PP-OCRv5_rec_server_infer.onnx` | PaddleOCR `PP-OCRv5 server det/rec` ONNX hattı | `PARSeq`, `ABINet`, `TRBA`, `CRNN`, `LPRNet`, `MMOCR` literatür ve aday model olarak incelendi; bkz. `deep-model-research-report.md` | Lisans, deploy kolaylığı ve mevcut dominant text başarısı nedeniyle canonical OCR olarak kaldı; lock-state ve adaptive cadence ile optimize edildi |
| Sürücü yüz anchor | `artifacts/models/driver_anchor/insightface/models/buffalo_l/det_10g.onnx` | InsightFace `SCRFD det_10g` | Bu görev için özel yeni detector eğitilmedi; hazır yüz anchor çözümü seçildi | Smoking ve attention alt görevleri için driver ROI kurmada yeterli bulundu; face anchor çağrı süresi ve davranışı canonical profilde ölçüldü |
| Telefon | `artifacts/models/phone_detector/ultralytics/yolo26m.pt` | YOLO26m tabanlı telefon detector artefaktı | Alternatif davranış yaklaşımı olarak `TSM`, `X3D`, `SlowFast`, `VideoMAE` kısa-klip sınıflandırıcıları literatürde incelendi; bkz. `deep-model-research-report.md` | Direct object evidence hattı, veri ve latency açısından daha uygun bulundu; `artifacts/eval/phone_yolo26m_v2_thr040/benchmark_summary.json` içinde `video_2` için `40` pozitif frame, `video_1/3` için `0` false positive doğrulandı |
| Sigara | `artifacts/models/cigarette_detector/local/cigarette_full_clean_gpu_best.pt` | YOLOv8s tabanlı lokal fine-tuned cigarette detector | Dış servis/remote yol, `YOLO26m` pseudo yaklaşımları ve crop/full veri varyantları kıyaslandı; literatürde davranış için `TSM`, `X3D`, `SlowFast` de incelendi; bkz. `deep-model-research-report.md` | Mevcut yarışma veri rejiminde en iyi hata profili bu modelde kaldı; `artifacts/eval/cigarette_full_clean_gpu_thr040/benchmark_summary.json` ve `...top1check_v2/benchmark_summary.json` canonical seçimi destekledi |
| Araç içi nesne | `yolov8s-world.pt` | `YOLO-World` prompt-driven detector | `GroundingDINO` ve başka prompt-detector yolları benchmarkta karşılaştırıldı; bkz. `artifacts/eval/cabin_object_benchmark_v1/` ve `deep-model-research-report.md` | Supporting object evidence için prompt esnekliği ve çalışma maliyeti dengeli bulundu; `artifacts/eval/cabin_object_benchmark_v7/benchmark_summary.json` ile korunmuştur |
| Yüz yönü | runtime `SixDRepNetFaceOrientationModel` | `SixDRepNet` head-pose estimation modeli | Alternatif davranış/video modelleri incelendi; ancak bu alt görev için lightweight pose modeli tercih edildi | `artifacts/eval/face_orientation_benchmark_smooth2/benchmark_summary.json` ile interval-level doğrulama yapıldı |
| Yorgunluk | `artifacts/models/fatigue/mediapipe/face_landmarker.task` | Google MediaPipe `Face Landmarker` + PERCLOS/kural tabanlı severity | Literatürde video-tabanlı yorgunluk sınıflandırma (`TSM`, `VideoMAE`, vb.) incelendi; veri azlığı nedeniyle landmark+rule hattı seçildi | `artifacts/eval/face_fatigue_benchmark_v3/benchmark_summary.json` ile üç videoda gereksiz alarm üretmeyen supporting hat doğrulandı |
| Hız/yörünge | `SceneCalibrationV2 + gate-based speed` | geometri + vanishing-point + zebra stripe scale + gate crossing | `BrnoCompSpeed`/Sochor kalibrasyon çizgisi, `Revaud` CCTV hız yaklaşımı ve başka monocular speed literatürü incelendi; bkz. `deep-model-research-report.md` ve `deep-data-research-report.md` | Canonical path olarak fail-closed v2 hattı seçildi; `artifacts/eval/trajectory_speed_benchmark_v2/benchmark_summary_v2.json` ve final canonical profil ile doğrulandı |
| Dangerous driving | runtime kuralı | multi-signal fusion derived label | Literatürdeki video davranış modelleri doğrudan tek-head olarak alınmadı; mevcut veri ve açıklanabilirlik kısıtı nedeniyle kural-füzyon tasarımı seçildi | `video_3` üzerinde derived label ve speed/attention/cabin sinyalleri birlikte üretildi; canonical profilde `30` adet `dangerous_driving` görülmektedir |

##### Literatürde Değerlendirilen Alternatifler ve Bu Projeye Etkileri

Bu projede kullanılan canonical modellerin tamamı “literatürdeki en yüksek doğruluk modeli” oldukları için değil, yarışma bağlamındaki veri miktarı, deploy kolaylığı, lisans, inference hızı ve açıklanabilirlik dengesi nedeniyle seçilmiştir. `deep-model-research-report.md` içinde araç/plaka detection için `RTMDet`, `PP-YOLOE-SOD`, `RT-DETR`; OCR için `PARSeq`, `ABINet`, `TRBA`, `CRNN`, `LPRNet`; video davranış için `TSM`, `X3D`, `SlowFast`, `TimeSformer`, `VideoMAE`; tracking için `ByteTrack`, `BoT-SORT`, `OC-SORT`; hız için `BrnoCompSpeed`/Sochor ve `Revaud` çizgisi ayrıntılı biçimde karşılaştırılmıştır. Bu literatür taraması, canonical hattın “rastgele seçilmiş modeller” değil, adaylar içinden mühendislik gerekçesiyle daraltılmış bir yapı olduğunu göstermektedir.

Bu bağlamda mevcut seçim mantığı şu şekilde özetlenebilir:

- detection/tracking tarafında `RTMDet` ve `PP-YOLOE-SOD` küçük plaka için daha kuvvetli teorik adaylar olarak değerlendirilmiş, ancak mevcut çalışan kanonik hat `YOLOv8s + ByteTrack` ile korunmuştur
- OCR tarafında `PARSeq` ve `ABINet` düşük kalite plaka için daha güçlü akademik adaylar olarak not edilmiş, fakat `PaddleOCR` lisans ve entegrasyon kolaylığı nedeniyle canonical tutulmuştur
- video davranış tarafında `TSM`, `X3D`, `SlowFast` ve `VideoMAE` güçlü referanslar olarak incelenmiş, ancak mevcut veri miktarı ve olay açıklanabilirliği nedeniyle bu turda direct object evidence + kural türetimi yaklaşımı tercih edilmiştir
- hız alanında literatürdeki kalibrasyon temelli yöntemler doğrudan tasarım referansı olmuştur; buna rağmen canonical runtime’da yalnız fail-closed supporting speed tutulmuş, “kesin yasal hız ölçümü” iddiasından kaçınılmıştır

Bu bölüm için doğrudan literatür atıfları:

- `deep-model-research-report.md`
- `deep-data-research-report.md`
- `artifacts/eval/phone_yolo26m_v2_thr040/benchmark_summary.json`
- `artifacts/eval/cigarette_full_clean_gpu_thr040/benchmark_summary.json`
- `artifacts/eval/cabin_object_benchmark_v7/benchmark_summary.json`
- `artifacts/eval/face_orientation_benchmark_smooth2/benchmark_summary.json`
- `artifacts/eval/face_fatigue_benchmark_v3/benchmark_summary.json`
- `artifacts/eval/trajectory_speed_benchmark_v2/benchmark_summary_v2.json`

#### 3.2.2 Kullanılan Veri ve Doğrulama Setleri

Bu aşamada veri kullanımı iki ayrı eksende ilerlemiştir:

1. yarışma tarafından sağlanan örnek video seti
2. görev-bazlı ek eğitim ve benchmark veri kümeleri

Doğrudan senaryo doğrulamasında kullanılan ana video seti:

- `video_1.mp4`: sürüş sırasında sigara kullanımı
- `video_2.mp4`: sürüş sırasında telefon kullanımı
- `video_3.mp4`: güvensiz/tehlikeli sürüş davranışı

Ek doğrulama setleri:

- `cig.mp4`: sigara var pozitif örnek
- `no_cig.mp4`: sigara yok negatif örnek

Yerel sigara modeli için eğitim veri seti:

- taban model: `YOLOv8s`
- veri seti: [Roboflow Cigarette Dataset v3](https://universe.roboflow.com/cigarette-c6554/cigarette-ghnlk/dataset/3)
- eğitim logu: `cig_model_log.txt`

Diğer görevler için strateji:

- plaka, OCR, yüz yönü, yüz anchor, fatigue ve YOLO-World kabin nesne hattı doğrudan bu repo içinde sıfırdan eğitilmemiş, hazır veya mevcut artefaktlar üzerinden seçilmiştir
- bu modellerin canonical hale gelmesi, yarışma örnek videoları ve ilgili benchmark artefaktlarıyla doğrulanmıştır

##### Dış Veri Kaynakları, Literatürde Önerilen Setler ve Lisans Notları

`deep-data-research-report.md` içinde dış veri stratejisi dört ana görev kümesi için sistematik biçimde çıkarılmıştır:

- plaka/OCR ve QoD farkı için `UFPR-ALPR`, `UFPR-SR-Plates`, `CCPD`, `AOLP`, `OpenALPR Benchmarks`
- araç içi davranış ve sürücü dikkat/yorgunluk için `DMD`, `Drive&Act`, `Brain4Cars`
- hız/telemetri için `comma2k19`, `BrnoCompSpeed`, `Drive360`, `UTFPR vehicle-dsm`
- transfer learning ve nesne ön-eğitimi için `BDD100K`, `Waymo Open Dataset`, `Open Images`

Bu veri kaynaklarının projeye etkisi üç farklı seviyede değerlendirilmiştir:

1. **doğrudan kullanılan veri**  
   Bu turda doğrudan eğitimde kullanılan açık dış veri, yerel sigara modeli için kullanılan `Roboflow Cigarette Dataset v3` olmuştur.

2. **tasarım ve literatür referansı olarak kullanılan veri**  
   `BrnoCompSpeed`, `comma2k19`, `UFPR-ALPR`, `UFPR-SR-Plates`, `CCPD`, `DMD`, `Drive&Act` gibi setler doğrudan bu sürümde canonical eğitime alınmamış; fakat hangi görev için nasıl bir veri stratejisi izleneceğini belirlemek üzere referans alınmıştır.

3. **gelecek eğitim/benchmark backlog'u**  
   Özellikle plaka/OCR ve sürücü davranışı tarafında, açık veri setleriyle ön-eğitim ve yarışma domainine ince ayar yapılması post-prereport geliştirme alanı olarak tutulmuştur.

Lisans açısından önemli notlar:

- `DMD`, `UFPR-ALPR`, `UFPR-SR-Plates`, `Brain4Cars` gibi birçok set araştırma/akademik kullanım kısıtları içermektedir
- `Waymo Open Dataset` ve bazı başka büyük veri setlerinde non-commercial veya yeniden dağıtım sınırları vardır
- yarışma tarafından sağlanan video ve dökümanlar ayrıca üçüncü taraflarla paylaşım yasağı taşımaktadır

Bu nedenle bu raporda veri stratejisi anlatılırken şu ayrım özellikle korunmalıdır:

- **kullanılan veri**
- **değerlendirilen / önerilen açık veri**
- **lisans nedeniyle yalnız referans olarak tutulan veri**

Bu alt bölüm için ana atıflar:

- `deep-data-research-report.md`
- `deep-model-research-report.md`
- `master_context.md`
- yarışma şartnamesi PDF

##### Benchmarkların Nasıl Üretildiği ve Hangi Artefaktlarla Doğrulandığı

Raporun savunulabilir olması için yalnız “şu modeli kullandık” demek yeterli değildir; model seçiminin nasıl üretildiği, hangi script ile benchmarklandığı ve hangi özet dosyadan okunduğu da açık olmalıdır. Mevcut repo içinde kullanılan ana benchmark üretim yolları şunlardır:

| Görev | Üretim script'i | Çıktı özeti | Raporlanan temel sonuç |
| --- | --- | --- | --- |
| Telefon | `scripts/benchmark-phone-yolo26.py` | `artifacts/eval/phone_yolo26m_v2_thr040/benchmark_summary.json` | `video_2` için `40` pozitif frame, `video_1/3` için `0` false positive |
| Sigara | `scripts/benchmark-cigarette-yolo26.py` | `artifacts/eval/cigarette_full_clean_gpu_thr040/benchmark_summary.json` ve `...top1check_v2/benchmark_summary.json` | `video_1` için `37` pozitif frame, `video_2/3` için `0`, overlap temizliği sonrası `total_boxes=37` |
| Kabin nesnesi | `scripts/benchmark-cabin-objects.py` | `artifacts/eval/cabin_object_benchmark_v7/benchmark_summary.json` | `video_2` için stabil `cabin:toy`, `video_3` için ağırlıklı `cabin:toy` |
| Yüz yönü | `scripts/benchmark-face-orientation.py` | `artifacts/eval/face_orientation_benchmark_smooth2/benchmark_summary.json` | smoothing=`2` ile interval-based doğrulama |
| Yorgunluk | `scripts/benchmark-face-fatigue.py` | `artifacts/eval/face_fatigue_benchmark_v3/benchmark_summary.json` | üç videoda agresif false alarm üretilmemesi |
| Hız/yörünge | `scripts/benchmark-trajectory-speed-v2.py` | `artifacts/eval/trajectory_speed_benchmark_v2/benchmark_summary_v2.json` | `video_2 ~7.73 km/h`, `video_3 max ~17.77 km/h`, `video_1 suppress` |
| Final canonical profil | `scripts/profile-canonical-runtime.py` | `artifacts/eval/full_pipeline_profile_optimized_v5/timing_report.json` | toplam `121.169s`, kalite acceptance korunmuş profil |

Bu benchmark yaklaşımı iki nedenle önemlidir:

- her modelin yalnız accuracy değil, false positive profili ve çalışma süresi de ölçülmüştür
- final canonical runtime'a alınan her kritik bileşen için en az bir tekrar üretilebilir benchmark artefaktı bırakılmıştır

#### 3.2.3 Sigara Tespiti Modeli Özel Özeti

Bu raporda ayrı vurgulanması gereken model, yerel sigara tespiti modelidir. Başlangıçta dış servis tabanlı bir yol denenmiş, ancak hem hız hem kontrol edilebilirlik açısından canonical yapıya uygun bulunmamıştır. Sonrasında YOLOv8s tabanlı yerel bir dedektör eğitilmiş ve bu model canonical runtime'a alınmıştır.

Bu seçim yalnız iç benchmarka değil, literatür bağlamına da oturmaktadır. `deep-model-research-report.md` içinde sigara/telefon gibi kısa-klip davranışlar için `TSM`, `X3D`, `SlowFast` ve `VideoMAE` gibi video modelleri güçlü adaylar olarak not edilmiştir. Ancak mevcut aşamada:

- yarışma örnek video sayısı çok sınırlıdır
- sigara nesnesi küçük ve ROI tabanlı object evidence ile yakalanabilir durumdadır
- modelin canonical runtime içindeki latency etkisi kritik önemdedir

Bu nedenle sigara için video-level temporal classifier yerine ROI tabanlı lokal detector yolu önce devreye alınmıştır. Bu, gelecekte video modeli denenmeyeceği anlamına gelmemekte; yalnız bu sürümde en savunulabilir canonical yolun bu olduğu anlamına gelmektedir.

Eğitimden çıkan iki ana aday şunlardır:

| Deney | Taban | Veri | Train/Val | Best Sonuç | Not |
| --- | --- | --- | --- | --- | --- |
| `cigarette_full_clean_gpu` | `YOLOv8s` | full görüntü, temiz set | `11205 / 593` görüntü | `P=0.846`, `R=0.833`, `mAP50=0.871`, `mAP50-95=0.553` | canonical seçilen model |
| `cigarette_crop_clean_gpu` | full modelden warm-start | crop veri seti | `16401 / 1000` görüntü | `P=0.868`, `R=0.852`, `mAP50=0.904`, `mAP50-95=0.609` | lokal benchmarkta negatif davranış ve genel akış açısından canonical seçilmedi |

`cigarette_full_clean_gpu` eğitim özeti:

- eğitim ortamı: `Tesla T4`, yaklaşık `14.9 GB` GPU belleği
- eğitim süresi: yaklaşık `2.658 saat`
- early stopping: `37. epoch`
- en iyi epoch: `31`
- validasyon sonu inference süresi: yaklaşık `4.7 ms/image`

Canonical seçim gerekçesi:

- `vehicle-face` koşusunda `video_1` için güçlü pozitif davranış
- `video_2` ve `video_3` için sıfır sigara false positive
- ROI başına tek kutu kuralı ve turn-aware mouth ROI ile birlikte daha güvenilir davranış
- dış servise göre çok daha hızlı ve kontrol edilebilir

Canonical smoking benchmark özeti:

| Video | Sampled Frame | Pozitif Frame | Sonuç |
| --- | --- | --- | --- |
| `cig.mp4` | `33` | `21` | pozitif örneği yakalıyor |
| `no_cig.mp4` | `41` | `0` | negatifte false positive yok |
| `video_1.mp4` | `141` | `37` | senaryo ile uyumlu |
| `video_2.mp4` | `153` | `0` | false positive yok |
| `video_3.mp4` | `128` | `0` | false positive yok |

Overlap temizliği sonrası özel not:

- `top-1 per ROI` kuralı ile aynı ROI içindeki çoklu sigara kutuları kaldırılmıştır
- bu temizlenmiş benchmarkta `video_1` için `positive_frames=37`, `total_boxes=37` olarak doğrulanmıştır

Görsel eklenecek: `cigarette_full_clean_gpu` eğitim eğrisi, epoch bazında validasyon metrikleri.

Görsel eklenecek: `full` ve `crop` sigara modeli kıyaslama tablosu veya sütun grafiği.

Görsel eklenecek: `video_1` annotated frame, mouth ROI içinde tek sigara bbox örneği.

Sigara modeli için ana atıflar:

- veri seti: [https://universe.roboflow.com/cigarette-c6554/cigarette-ghnlk/dataset/3](https://universe.roboflow.com/cigarette-c6554/cigarette-ghnlk/dataset/3)
- eğitim logu: `cig_model_log.txt`
- benchmark: `artifacts/eval/cigarette_full_clean_gpu_thr040/benchmark_summary.json`
- overlap temizliği benchmarkı: `artifacts/eval/cigarette_full_clean_gpu_thr040_top1check_v2/benchmark_summary.json`
- canonical model artefaktı: `artifacts/models/cigarette_detector/local/cigarette_full_clean_gpu_best.pt`

#### 3.2.4 Canonical Çıkarım Hattı ve Karar Mantığı

Canonical runtime'ın çıkarım akışı performans ve güvenlik dengesini gözeten tekil bir code path olarak tasarlanmıştır. Bu yapı, farklı modlar veya compatibility fallback'ler taşımadan çalışır.

Başlıca ilkeler:

- `vehicle / tracker / plate / phone / smoking / speed` her sampled frame'de çalışır
- `face_orientation`, `fatigue`, `cabin_object` daha düşük cadence ile çalışır
- `plate + OCR` dominant text lock oluştuğunda adaptif cadence'e geçer
- supporting sinyaller behavior label'ı doğrudan ezmez; `derived_labels` ve `explanation_tags` üzerinden kararı zenginleştirir
- speed/yörünge canonical supporting sinyaldir; ana davranış sınıfı değildir

Current canonical decision outputs:

- `behavior_label`: `normal`, `smoking`, `phone_call`
- `derived_labels`:
  - `cabin_distraction_present`
  - `cabin:*`
  - `driver_attention_off_center`
  - `driver_eye_fatigue_risk`
  - `dangerous_driving`
  - `speed_kmh:<deger>`

`dangerous_driving` etiketi doğrudan bir tek model çıkışı değildir. Bu etiket, yeterli hız + dikkat/nesne/davranış riskinin birlikte görülmesi durumunda türetilen çoklu sinyal karar etiketi olarak tasarlanmıştır. Bu yaklaşım, yarışmanın “yol güvenliğini tehdit eden diğer sürücü davranışları” maddesine daha savunulabilir bir mühendislik cevabı vermektedir.

#### 3.2.5 Hız ve Yörünge Tasarımı

Hız tespiti canonical yapıda doğrudan final davranış sınıfı olarak değil, supporting/debug sinyali olarak tutulmuştur. Bunun nedeni, hız tahmininin plaka veya sigara tespitine kıyasla daha yüksek geometrik hassasiyet gerektirmesidir.

Canonical yaklaşım:

- `SceneCalibrationV2`
- `GlobustVP + zebra stripe scale`
- `vehicle_bbox bottom-center`
- `gate-based speed estimation`

Temel özellikler:

- kalibrasyon güveni düşükse değer üretilmez
- hız için `warming_up` ve `suppressed_low_reliability` gibi fail-closed durumlar bulunur
- `video_1` için yanlış hız üretmek yerine suppress tercih edilmiştir
- `video_2` ve `video_3` için faydalı supporting değerler korunmuştur

Güncel canonical supporting speed özeti:

| Video | Sonuç |
| --- | --- |
| `video_1` | suppress / warming_up |
| `video_2` | yaklaşık `7.73 km/h` |
| `video_3` | maksimum yaklaşık `17.77 km/h` |

Bu nedenle hız alanı raporda “supporting/debug estimate” olarak konumlandırılmalı, “kesin yasal hız ölçümü” gibi sunulmamalıdır.

Görsel eklenecek: `video_2` için gate çizgileri ve speed overlay örneği.

Görsel eklenecek: `video_3` için tehlikeli sürüş senaryosunda speed + derived label örneği.

Bu bölüm için ana atıflar:

- `PIPELINE.md`
- `configs/runtime.yaml`
- `src/pipeline/runtime/offline_runner.py`
- `src/pipeline/runtime/components.py`
- `src/pipeline/runtime/scene_geometry_v2.py`
- `src/pipeline/runtime/speed_gates.py`
- `artifacts/eval/full_pipeline_profile_optimized_v5/timing_report.json`
- `artifacts/eval/face_fatigue_benchmark_v3/benchmark_summary.json`
- `artifacts/eval/cabin_object_benchmark_v5/benchmark_summary.json`

#### 3.2.6 Deney Ortamı ve Donanım Özeti

Projede iki farklı donanım bağlamı vardır:

1. model eğitimi yapılan bulut/notebook ortamı
2. canonical runtime ve profiling yapılan yerel geliştirme ortamı

**Sigara modeli eğitim donanımı**

| Bileşen | Değer |
| --- | --- |
| GPU | `Tesla T4` |
| GPU bellek | yaklaşık `14.9 GB` |
| Framework | `Ultralytics 8.4.31`, `torch 2.10.0+cu128` |

**Canonical runtime profiling donanımı**

| Bileşen | Değer |
| --- | --- |
| CPU | `Intel Core Ultra 7 255HX` |
| RAM | yaklaşık `32 GB` |
| GPU | `NVIDIA GeForce RTX 5070 Ti Laptop GPU` |
| Ek GPU | `Intel Graphics` |

Bu ayrım raporda önemlidir; çünkü eğitim ve inference aynı cihazda yapılmamıştır. Eğitim loglarından çıkan süreler ile local profiling süreleri bu nedenle farklı bağlamlarda değerlendirilmelidir.

### 3.3. Yazılım Mimari Tasarımı (20 Puan)

Bu alt başlıkta istemci uygulama implementasyonu tamamlanmış biçimde anlatılmamaktadır; çünkü uygulama tarafı farklı ekip üyesi tarafından geliştirilmektedir. Buna rağmen sistem mimarisinin rapor bütünlüğü için, mobil uygulamanın sunucu ve inference hattı ile nasıl konuşacağı, hangi ekranlarda hangi veriyi göstereceği ve hangi ağ API'lerine hangi uçlardan dokunacağı belirlenmiştir.

#### 3.3.1 Backend ve Inference Servis Yapısı

Önerilen mimari aşağıdaki bileşenlerden oluşur:

- video ingest servisi
- inference worker
- canonical runtime
- evidence storage katmanı
- QoD orchestration katmanı
- mobil istemciye sonuç dönen servis katmanı

Bu yapıdaki sorumluluklar:

| Bileşen | Görev |
| --- | --- |
| Video ingest | kamera akışını almak ve inference worker'a iletmek |
| Inference worker | canonical runtime'ı çalıştırmak |
| Evidence layer | `events`, `evidence`, sidecar metriklerini tutmak |
| QoD orchestration | trigger geldiğinde ağ talebini yönetmek |
| Client API | mobil uygulamaya olay özetlerini ve detaylarını iletmek |

#### 3.3.2 Mobil Uygulamaya Sunulacak Arayüz Sözleşmesi

Mobil istemciye dönmesi beklenen minimum olay objesi:

```json
{
  "track_id": "string",
  "behavior_label": "normal|smoking|phone_call",
  "derived_labels": ["..."],
  "plate_text": "string|null",
  "qod_state": "off|requested|active",
  "qod_trigger_reason": "string",
  "explanation_tags": ["..."]
}
```

Mobil uygulama ekranında beklenen ana bloklar:

- canlı kamera görünümü veya son olay kare özeti
- plaka ve araç bilgisi
- risk etiketi
- destekleyici açıklama etiketleri
- QoD durumu
- olay listesi / geçmiş kayıtlar

#### 3.3.3 Number Verification ve QoD Entegrasyon Noktaları

Bu aşamada API erişimi henüz verilmediği için, canlı operator-side entegrasyon yapılmamıştır. Ancak aşağıdaki tasarım hazır tutulmuştur:

**Number Verification**

- amaç: kullanıcı veya araç sistemi doğrulamasını ağ tabanlı sessiz doğrulama ile yapmak
- entegrasyon noktası: mobil uygulamanın giriş veya cihaz eşleştirme akışı
- rapor seviyesi durum: mimari olarak ayrılmış, implementasyon bu raporda placeholder durumunda

**Quality on Demand**

- amaç: kritik veya belirsiz anlarda kısa süreli yüksek kalite istemek
- tetik koşulları:
  - `borderline_behavior`
  - `low_plate_conf`
  - `small_plate`
  - `ocr_instability`
  - gerekirse `high_blur`
- etkisi:
  - daha yüksek kalite burst
  - aynı araç üzerinde post-QoD OCR ve davranış yeniden doğrulaması

Burada vurgulanması gereken nokta, QoD'nin “sürekli açık yüksek kalite” biçiminde değil, **olay temelli ve ölçülebilir fayda üreten** bir mekanizma olarak tasarlanmış olmasıdır.

#### 3.3.4 Uygulama Tarafı İçin Doldurulacak Placeholder Alanları

Bu alt bölüm, uygulama ekibi tarafından tamamlanmalıdır:

- ekran sayısı ve isimleri
- kullanıcı akışı
- giriş/doğrulama akışı
- canlı olay ekranı
- olay detay ekranı
- ağ API çağrısı yapan istemci katmanı
- hata durumları ve kullanıcı bilgilendirmesi

Görsel eklenecek: Mobil uygulama wireframe placeholder, olay listesi ve olay detay ekranı.

Görsel eklenecek: QoD istek öncesi ve sonrası kullanıcıya gösterilecek durum akışı.

Bu bölüm için ana atıflar:

- `master_context.md`
- `PIPELINE.md`
- `src/pipeline/schemas/event.py`
- `src/pipeline/runtime/offline_runner.py`

---

## 4. YÖNTEM (20 PUAN)

Bu projede yöntem, yarışma aşamalarına uygun biçimde dört ana fazda tasarlanmıştır:

1. veri ve gereksinim analizi
2. görev-bazlı model seçimi ve doğrulama
3. canonical runtime entegrasyonu
4. 5G API entegrasyonu ve final hazırlığı

### Faz 1: Problem ve veri seti analizi

- şartname, ÖTR şablonu ve `master_context` birlikte okunarak hedef görevler çıkarılmıştır
- sağlanan `video_1`, `video_2`, `video_3` senaryoları görev bazlı etiketlenmiştir
- plaka, hız, sigara, telefon, tehlikeli sürüş, yorgunluk ve kabin içi unsur tespiti için ayrı karar hattı gerekliliği belirlenmiştir

### Faz 2: Model seçimi ve benchmark

- her görev için tek bir genel model yerine görev-bazlı model seçimi yapılmıştır
- sigara tespiti için dış servis yerine lokal fine-tuned model tercih edilmiştir
- kabin nesnesi, fatigue, face orientation, phone ve speed için ayrı benchmark hatları kurulmuştur
- her model yalnız doğruluk değil, yanlış alarm ve runtime etkisi açısından da değerlendirilmiştir

### Faz 3: Canonical runtime oluşturma

- eski/yan dallar yerine tek canonical runtime tutulmuştur
- derived label ve evidence yapısı eklenmiştir
- direct behavior ve supporting signal ayrımı netleştirilmiştir
- speed/trajectory fail-closed hale getirilmiştir
- local smoking detector ile dış servis bağımlılığı kaldırılmıştır

### Faz 4: Runtime optimizasyonu

- supporting sinyaller multi-rate scheduler ile seyreltilmiştir
- `plate/OCR` hattı text lock ile adaptif cadence'e alınmıştır
- high-res QoD rerun yalnız plaka/ocr kaynaklı QoD nedenlerine daraltılmıştır
- canonical runtime kaliteyi koruyarak toplam `121.169s` profile ulaşmıştır

### Faz 5: Final öncesi API entegrasyonu

Bu faz henüz tamamlanmamıştır. API erişimi verildiğinde yapılacak işler:

- Number Verification gerçek entegrasyonu
- Quality on Demand gerçek entegrasyonu
- pre/post QoD farkının ölçülmesi
- uygulama ekranına gerçek API durumlarının bağlanması

Görsel eklenecek: Yöntem akış şeması, offline veri analizi -> model benchmark -> canonical runtime -> QoD entegrasyonu zinciri.

Bu bölüm için ana atıflar:

- `master_context.md`
- `NOTES.md`
- `artifacts/eval/full_pipeline_profile_optimized_v5/timing_report.json`
- `cig_model_log.txt`
- `deep-model-research-report.md`
- `deep-data-research-report.md`

---

## 5. ÖZGÜNLÜK (10 PUAN)

Projenin özgün tarafı, yalnızca bir nesne tespiti sistemi kurmak değil; 5G ağ kabiliyetlerini gerçekten sistem davranışına etki eden bir bileşen olarak konumlayan, fail-closed mantıkla çalışan, açıklanabilir ve yarışma akışına uygun bir inference mimarisi kurmaktır.

Özgün görülen başlıca yönler şunlardır:

1. **Tek canonical runtime yaklaşımı**
   - çoklu demo yolu, compatibility branch'i veya birbirini bozan alternatif akışlar yerine tek current-state code path kullanılmıştır
   - bu, sistemin savunulabilirliğini ve denetlenebilirliğini artırmaktadır

2. **Olay-temelli QoD mantığı**
   - QoD sürekli açık tutulan bir kalite yükseltme mekanizması olarak değil, belirsiz/kritik anı daha yüksek doğrulama ile çözmek için tasarlanmıştır
   - şartnamedeki 5G kaynaklarının akıllı kullanımı beklentisiyle uyumludur

3. **Doğrudan davranış kanıtı ile supporting signal ayrımı**
   - sigara ve telefon doğrudan behavior evidence olarak ele alınmıştır
   - fatigue, face orientation, cabin object ve speed ise supporting/debug sinyal olarak tutulmuştur
   - bu ayrım, karar kalitesini yükseltirken yanlış alarm riskini kontrol altında tutmaktadır

4. **Dış servisten lokale geçiş**
   - sigara tespitinde dış servise bağımlı bir yol yerine, kontrolü tamamen ekipte olan yerel model yolu tercih edilmiştir
   - bu geçiş yalnız hız değil, sistem sahipliği ve yarışma gününde bağımsız çalışma açısından da avantaj sağlamaktadır

5. **Açıklanabilirlik ve kanıt paketi**
   - sistem yalnız son etiketi üretmez; aynı zamanda evidence kayıtları, annotated video ve türetilmiş açıklama etiketleriyle kararın nedenini izlenebilir hale getirir

6. **Literatürden seçilmiş ama birebir kopyalanmamış mühendislik sentezi**
   - plaka/OCR tarafında `PARSeq`, `ABINet`, `PaddleOCR`, `LPRNet`, `CRNN/TRBA` gibi literatür adayları değerlendirilmiş; mevcut repo hattında deploy kolaylığı yüksek olan yol seçilmiştir
   - detection/tracking tarafında `RTMDet`, `PP-YOLOE-SOD`, `RT-DETR`, `ByteTrack`, `BoT-SORT`, `OC-SORT` gibi adaylar karşılaştırılmış; mevcut canonical yol bu tarama ışığında daraltılmıştır
   - hız tarafında `BrnoCompSpeed` ve `Revaud` çizgileri referans alınmış; fakat canonical runtime'da supporting/debug ve fail-closed pozisyonu korunmuştur

7. **Veri stratejisinde açık veri + yarışma verisi ayrımının açık tutulması**
   - `deep-data-research-report.md` ile açık veri setleri görev bazında sistematik biçimde taranmıştır
   - ancak raporda açıkça hangi verinin gerçekten kullanıldığı, hangisinin yalnız gelecek eğitim/backlog referansı olduğu ayrılmıştır
   - bu ayrım, hem lisans uyumluluğu hem de abartılı iddialardan kaçınmak açısından önemlidir

Bu özgünlük noktaları, doğrudan piyasadaki “sadece detector gösteren demo” çizgisinden ayrılmaktadır. Burada amaç tekil model doğruluğu değil, canlı yol güvenliği problemi için uçtan uca, ağ farkındalığı olan, olay-temelli ve mühendislik olarak savunulabilir bir çözüm sunmaktır.

---

## 6. ZAMAN PLANLAMASI (5 PUAN)

Aşağıdaki plan, ön rapor aşamasından final aşamasına kadar olan işleri yüksek seviyede ayırmak için hazırlanmıştır. Tarihler yarışma takvimine göre revize edilebilir.

| Faz | İçerik | Durum |
| --- | --- | --- |
| Faz 1 | Şartname, ÖTR ve görev analizi | Tamamlandı |
| Faz 2 | Görev-bazlı benchmark ve model seçimi | Büyük ölçüde tamamlandı |
| Faz 3 | Canonical runtime entegrasyonu | Tamamlandı |
| Faz 4 | Local smoking detector eğitimi ve benchmark | Tamamlandı |
| Faz 5 | Runtime optimizasyonu ve profiling | Tamamlandı |
| Faz 6 | Ön raporun yazımı ve görsel yerleşimi | Devam ediyor |
| Faz 7 | API erişimi sonrası QoD/Number Verification gerçek entegrasyonu | Beklemede |
| Faz 8 | Mobil uygulama entegrasyonu ve son kullanıcı akışı | Uygulama ekibi tarafından tamamlanacak |
| Faz 9 | Final validasyonu, saha demosu ve sunum | Planlandı |

Önerilen takip yöntemi:

- görev bazlı issue/TODO takibi
- benchmark artefaktlarının klasör bazlı saklanması
- canonical runtime değişikliklerinin test + profil ile birlikte doğrulanması
- her ana karardan sonra `NOTES.md` ve `PIPELINE.md` güncellemesi

Bu yaklaşımın amacı, rapor yazımı, model çalışması ve yarışma demosu arasında kopukluk oluşmasını önlemektir.

---

## 7. PROJE RAPOR DÜZENİ VE KAYNAKÇA (5 PUAN)

Bu metin doğrudan son rapor değil, son rapora dönüştürülecek teknik ana metin olarak hazırlanmıştır. Resmi teslimden önce aşağıdaki biçim kontrolleri uygulanmalıdır:

- kapak ve içindekiler iki ayrı sayfa olacak
- sayfa toplamı 3 ile 10 arasında tutulacak
- Arial / Arial Black, 12 / 14 punto, 1.15 satır aralığı, iki yana yaslı biçim korunacak
- kişisel veri içeren takım tablosu kullanılmayacak
- gereksiz tekrar eden cümleler temizlenecek
- görseller uygun yerleşimde ve açıklama notu ile eklenecek

### 7.1 Kullanılması Önerilen Görseller

Raporun son haline aşağıdaki görsellerin eklenmesi önerilir:

1. Genel sistem mimarisi blok şeması
2. Canonical inference akış şeması
3. `video_1` sigara annotated frame
4. `video_2` telefon ve kabin nesnesi annotated frame
5. `video_3` dangerous driving ve speed supporting overlay frame
6. Sigara modeli eğitim grafiği
7. Canonical profiling sonuç özeti veya zaman grafiği

### 7.2 Repo İçi Kanıt ve Artefakt Listesi

Rapor yazımında doğrudan kullanılan temel artefaktlar:

- `master_context.md`
- `PIPELINE.md`
- `NOTES.md`
- `deep-model-research-report.md`
- `deep-data-research-report.md`
- `configs/runtime.yaml`
- `src/pipeline/runtime/offline_runner.py`
- `artifacts/eval/full_pipeline_profile_optimized_v5/timing_report.json`
- `artifacts/eval/cigarette_full_clean_gpu_thr040/benchmark_summary.json`
- `artifacts/eval/cigarette_full_clean_gpu_thr040_top1check_v2/benchmark_summary.json`
- `artifacts/eval/cabin_object_benchmark_v7/benchmark_summary.json`
- `artifacts/eval/face_fatigue_benchmark_v3/benchmark_summary.json`
- `artifacts/eval/face_orientation_benchmark_smooth2/benchmark_summary.json`
- `artifacts/eval/phone_yolo26m_v2_thr040/benchmark_summary.json`
- `artifacts/eval/trajectory_speed_benchmark_v2/benchmark_summary_v2.json`
- `scripts/benchmark-phone-yolo26.py`
- `scripts/benchmark-cigarette-yolo26.py`
- `scripts/benchmark-cabin-objects.py`
- `scripts/benchmark-face-orientation.py`
- `scripts/benchmark-face-fatigue.py`
- `scripts/benchmark-trajectory-speed-v2.py`
- `scripts/profile-canonical-runtime.py`
- `cig_model_log.txt`

Frame-bazlı sonuçlar ve zaman eksenli yan artefaktlar:

- `artifacts/eval/full_pipeline_profile_optimized_v5/video_1/events.jsonl`
- `artifacts/eval/full_pipeline_profile_optimized_v5/video_1/evidence.jsonl`
- `artifacts/eval/full_pipeline_profile_optimized_v5/video_2/events.jsonl`
- `artifacts/eval/full_pipeline_profile_optimized_v5/video_2/evidence.jsonl`
- `artifacts/eval/full_pipeline_profile_optimized_v5/video_2/speed_metrics.jsonl`
- `artifacts/eval/full_pipeline_profile_optimized_v5/video_3/events.jsonl`
- `artifacts/eval/full_pipeline_profile_optimized_v5/video_3/evidence.jsonl`
- `artifacts/eval/full_pipeline_profile_optimized_v5/video_3/speed_metrics.jsonl`

Bu dosyalar, rapor içinde kullanılacak frame-frame tablo, zaman grafiği ve olay örneği görsellerinin ham kaynağıdır.

### 7.3 Kaynakça Taslağı

Resmi raporda aşağıdaki dış kaynaklar kaynakçaya standart bibliyografik biçimde eklenmelidir:

1. TEKNOFEST 2026 5G & Yapay Zeka ile Akıllı Yol Güvenliği Yarışması Şartnamesi.
2. 5G & Yapay Zeka ile Akıllı Yol Güvenliği Yarışması Ön Tasarım Raporu Şablonu.
3. `deep-model-research-report.md` içinde incelenen temel model literatürü.
4. `deep-data-research-report.md` içinde incelenen temel veri setleri ve lisans notları.
5. Roboflow Cigarette Dataset v3.
6. Ultralytics YOLOv8 dokümantasyonu ve YOLOv8 model kartları.
7. PaddleOCR / PP-OCR resmi dokümantasyonu.
8. InsightFace / SCRFD resmi kaynakları.
9. SixDRepNet resmi kaynakları.
10. MediaPipe Face Landmarker resmi kaynakları.
11. YOLO-World resmi kaynakları.
12. ByteTrack makalesi ve resmi repo.
13. BrnoCompSpeed / Sochor hız kalibrasyon literatürü.
14. Revaud ve arkadaşlarının CCTV hız kestirimi literatürü.
15. RTMDet, PP-YOLOE-SOD ve RT-DETR resmi model dökümanları.
16. PARSeq, ABINet, TRBA, CRNN ve LPRNet OCR literatürü.
17. TSM, X3D, SlowFast, TimeSformer ve VideoMAE davranış/video model literatürü.
18. DMD, Drive&Act, Brain4Cars, comma2k19, Drive360, UFPR-ALPR, UFPR-SR-Plates, CCPD, AOLP, BDD100K, Waymo Open Dataset ve Open Images veri seti sayfaları.

Örnek kaynakça yazımı:

- Ultralytics. YOLOv8 Documentation. Erişim adresi ve erişim tarihi eklenecek.
- Roboflow Universe. Cigarette Dataset v3. Erişim adresi ve erişim tarihi eklenecek.
- PaddleOCR. PP-OCR resmi model dökümanları. Erişim adresi ve erişim tarihi eklenecek.
- Zhang et al. `ByteTrack: Multi-Object Tracking by Associating Every Detection Box`. Bibliyografik bilgi eklenecek.
- Sochor et al. trafik kamerasından monoküler hız ölçümü ve kamera kalibrasyonu çalışmaları. Bibliyografik bilgi eklenecek.
- Revaud et al. düşük kaliteli CCTV videolarından hız kestirimi çalışması. Bibliyografik bilgi eklenecek.
- Drive&Act ve DMD veri seti yayınları. Bibliyografik bilgi eklenecek.
- UFPR-ALPR, UFPR-SR-Plates ve CCPD veri seti yayınları. Bibliyografik bilgi eklenecek.

### 7.3.1 Kaynakçada Adı Açık Geçmesi Gereken Temel Model/Paper Başlıkları

Final kaynakça yazılırken aşağıdaki model ve makale başlıklarının açık biçimde kullanılması önerilir:

- `ByteTrack: Multi-Object Tracking by Associating Every Detection Box`
- `RT-DETR: Real-Time Detection Transformer`
- `RTMDet` ailesinin resmi makalesi ve/veya OpenMMLab dökümanı
- `PARSeq: Scene Text Recognition with Permuted Autoregressive Sequence Models`
- `An End-to-End Trainable Neural Network for Image-Based Sequence Recognition and Its Application to Scene Text Recognition` (`CRNN`)
- `TSM: Temporal Shift Module for Efficient Video Understanding`
- `X3D: Expanding Architectures for Efficient Video Recognition`
- `SlowFast Networks for Video Recognition`
- `Is Space-Time Attention All You Need for Video Understanding?` (`TimeSformer`)
- `VideoMAE: Masked Autoencoders are Data-Efficient Learners for Self-Supervised Video Pre-Training`
- `YOLO-World: Real-Time Open-Vocabulary Object Detection`
- `SixDRepNet` head pose estimation çalışması
- `BrnoCompSpeed` ve Sochor çizgisindeki monoküler hız kalibrasyon makaleleri
- `Revaud` ve arkadaşlarının ICCV 2021 CCTV hız kestirimi çalışması

Bu başlıklar, [C:\Users\Alperen\Desktop\5g_guvenlik\deep-model-research-report.md](/C:/Users/Alperen/Desktop/5g_guvenlik/deep-model-research-report.md) içinde taranan literatürün raporun resmi kaynakçasına dönüştürülmesi için çekirdek liste olarak kullanılmalıdır.

### 7.4 Rapor İçinde Adı Açıkça Geçirilmesi Gereken Model ve Veri Seti Listesi

Resmi raporda yalnız kısa model aileleri değil, aşağıdaki tam adların da açıkça geçirilmesi önerilir:

- `Ultralytics YOLOv8s`
- `ByteTrack`
- `license_plate_yolov8n` plaka detector artefaktı
- `PaddleOCR PP-OCRv5 server det/rec`
- `InsightFace SCRFD (buffalo_l / det_10g)`
- `YOLO26m` phone detector artefaktı
- `YOLOv8s` tabanlı `cigarette_full_clean_gpu_best.pt`
- `YOLO-World`
- `SixDRepNet`
- `MediaPipe Face Landmarker`
- `SceneCalibrationV2 + gate-based speed estimation`

Literatür ve kıyas amaçlı adı açıkça geçirilecek adaylar:

- `RTMDet`
- `PP-YOLOE-SOD`
- `RT-DETR`
- `PARSeq`
- `ABINet`
- `TRBA`
- `CRNN`
- `LPRNet`
- `TSM`
- `X3D`
- `SlowFast`
- `TimeSformer`
- `VideoMAE`
- `BoT-SORT`
- `OC-SORT`
- `BrnoCompSpeed`
- `comma2k19`
- `DMD`
- `Drive&Act`
- `UFPR-ALPR`
- `UFPR-SR-Plates`
- `CCPD`
- `BDD100K`
- `Waymo Open Dataset`
- `Open Images`

### 7.5 Son Durumun Kısa Teknik Özeti

Ön rapora girecek mevcut doğrulanmış teknik durum:

- `video_1`: canonical sistem `smoking` tespiti üretmektedir
- `video_2`: canonical sistem `phone_call` tespiti ve kabin dikkat dağıtıcı unsur kanıtı üretmektedir
- `video_3`: canonical sistem `dangerous_driving` türetilmiş etiketi ve yaklaşık `17.8 km/h` supporting speed bilgisi üretmektedir
- yorgunluk benchmarkında verilen üç videoda gereksiz alarm üretilmemiştir
- local smoking modeline geçiş ile dış servis bağımlılığı kaldırılmıştır
- canonical runtime optimizasyonu sonrası toplam üç video profili `121.169s` seviyesine inmiştir

Bu değerler, ön raporda “tam production-ready gerçek zaman” iddiası için değil, **yarışma görevine uygun, optimize edilmiş, tek canonical inference hattı** iddiası için kullanılmalıdır.

---

## EK NOT: Görsel Yerleşim İçin Önerilen Metinler

Bu bölüm resmi rapora aynen taşınmayabilir; görsel yerleştiren ekip için kısa açıklama notu olarak kullanılabilir.

- Görsel eklenecek: `video_1` annotated frame, sürücünün sigara kullandığı an, driver ROI ve cigarette bbox birlikte görünür.
- Görsel eklenecek: `video_2` annotated frame, telefon tespiti ve `cabin:toy` supporting object örneği.
- Görsel eklenecek: `video_3` annotated frame, `dangerous_driving` türetilmiş etiketi ve speed overlay.
- Görsel eklenecek: Profiling bar chart, `vehicle_detector`, `phone_detector`, `plate_detector`, `smoking_detector` süre dağılımı.
- Görsel eklenecek: Sigara modeli eğitim grafiği, epoch bazında `mAP50` ve `mAP50-95`.
- Görsel eklenecek: `video_2` için frame-bazlı `events/evidence/speed` zaman çizelgesi.
- Görsel eklenecek: `video_3` için frame-bazlı dangerous driving kararının zaman içindeki oluşumu.
