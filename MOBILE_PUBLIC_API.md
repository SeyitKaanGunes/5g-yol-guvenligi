# Mobile Public API Runbook

Bu dosya PC'deki canonical model sunucusunu sadece ekip cihazlarının bağlanacağı public bir demo API olarak açmak içindir.

## Güvenlik Kuralı

- Server `MOBILE_API_TOKEN` olmadan başlamaz.
- REST istekleri `X-API-Token` veya `Authorization: Bearer` ile doğrulanır.
- WebSocket ve annotated video URL'leri `?token=` query parametresiyle doğrulanır.
- Replay kaynağı yalnız `video_1.mp4`, `video_2.mp4`, `video_3.mp4` olabilir.
- Aynı anda yalnız bir model run `processing` durumda olabilir.

## PC Server

PowerShell:

```powershell
$env:MOBILE_API_TOKEN = "en-az-16-karakterlik-gizli-token"
.venv\Scripts\python.exe scripts\serve-mobile-api.py --config configs/runtime.yaml --host 0.0.0.0 --port 8000
```

Yerel LAN testi:

```powershell
Invoke-RestMethod `
  -Method Get `
  -Uri "http://127.0.0.1:8000/api/v1/models" `
  -Headers @{ "X-API-Token" = $env:MOBILE_API_TOKEN }
```

## Stable Public Tunnel

Kalıcı ekip demosu için Cloudflare named tunnel kullanılır:

```text
https://trafik-api.alperenaydin.site
wss://trafik-api.alperenaydin.site/ws/events
```

Başlatma:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts\start-stable-mobile-api.ps1
```

Bu modda PC kapanıp açılsa bile URL değişmez. Server ve tunnel tekrar başlatılmalıdır.

## Quick Public Tunnel

Public erişim için ham router port-forward yerine HTTPS tünel kullanılmalı. Tünel URL'si örneği:

```text
https://<tunnel-host>
wss://<tunnel-host>/ws/events
```

Mobil uygulama Settings:

- REST API base: `https://<tunnel-host>/api/v1`
- WebSocket event kanalı: `wss://<tunnel-host>/ws/events`
- API token: PowerShell'deki `MOBILE_API_TOKEN`

## Demo Akışı

1. PC server'ı başlat.
2. Stable veya quick public HTTPS tüneli aç.
3. Mobil uygulamada Live API seç.
4. REST base, WS URL ve API token değerlerini gir.
5. Home ekranından `video_1.mp4`, `video_2.mp4` veya `video_3.mp4` replay başlat.
