# TEKNOFEST Offline Vision PoC

Bu repo, 5G Akilli Yol Guvenligi yarismasi icin mevcut videolar uzerinde kosan moduler bir goruntu isleme PoC'u icerir.

## Kurulum

```bash
/opt/homebrew/bin/python3.11 -m venv .venv
.venv/bin/pip install -e .
```

## Calistirma

```bash
.venv/bin/python run_pipeline.py --config configs/default_pipeline.yaml --input videolar --output-dir outputs
```

Mobil uygulamanin baglanabilecegi backend servisini calistirmak icin:

```bash
.venv/bin/python run_backend.py
```

Annoteli videolari uretmek icin:

```bash
.venv/bin/python render_annotated_videos.py --config configs/default_pipeline.yaml --videos videolar --json-dir outputs --output-dir outputs/annotated
```

## Cikti

- `outputs/video_1.json`
- `outputs/video_2.json`
- `outputs/video_3.json`
- `outputs/manifest.json`
- `outputs/annotated/video_1_annotated.mp4`
- `outputs/annotated/video_2_annotated.mp4`
- `outputs/annotated/video_3_annotated.mp4`

Her JSON dosyasi frame-bazli kayitlari ve tek bir video ozeti nesnesini icerir.

## Notlar

- V1 hiz cikisi `estimated speed` olarak uretilir.
- V1 OCR kolu yerel OCR + plate post-processing ile calisir; agir plate modelleri sonradan takilabilecek sekilde adapter mantigi korunmustur.
- V1 kabin kolu MediaPipe tabanli face/hand geometri sinyalleri kullanir; ileride ayri phone/cigarette detectorleri eklenebilir.
- Backend katmani `FastAPI + REST + WebSocket` yapisiyla eklenmistir.
- `Number Verification`, `QoD`, `dashboard`, `live session`, `event history` ve canli event stream endpointleri mevcuttur.
- Event history varsayilan olarak yerel `outputs/*.json` analiz ciktilarindan uretilir; `SQLAlchemy` tabanli veritabani ve opsiyonel `Redis` cache destegi vardir.
