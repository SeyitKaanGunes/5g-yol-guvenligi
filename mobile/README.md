# Soft-Tech Safety Mobile

React Native tabanli iOS + Android MVP istemcisi.

## Kapsam

- `Splash -> Number Verification -> Main Tabs` akisi
- `Dashboard`, `Canli`, `Sonuclar` ekranlari
- HLS video yuzeyi + WebSocket tabanli canli event akisi
- Number Verification ve QoD icin adapter tabanli servis katmani
- Varsayilan olarak `auto` mod: yerel backend varsa remote, yoksa typed mock servisler

## Komutlar

```bash
npm install
npm run start
npm run typecheck
npm run lint
npm test
```

## iOS

```bash
npm run pods
npm run ios
```

Not: Bu makinede `pod install` denemesi sirasinda `RNWorklets` pod spec cozumlemesi icin repo guncellemesi ihtiyaci cikti. `npm run pods` komutu bu durumu hedefler.

## Android

```bash
npm run android
```

Ilk Gradle calistirmasi buyuk artifact indirmeleri nedeniyle uzun surebilir.

## Mock Notlari

- Telefon numarasi `0000` ile biterse eslesme hatasi doner.
- Telefon numarasi `8888` ile biterse ag hatasi simule edilir.
- Telefon numarasi `9999` ile biterse timeout simule edilir.

## Yerel Backend

Uygulama varsayilan olarak `auto` modda calisir. Repo kokunde:

```bash
.venv/bin/python run_backend.py
```

komutu aciksa mobil uygulama REST + WebSocket backend'ine baglanir. Sunucuya ulasilamazsa mock servislere geri duser.

## Dizinler

- `src/api`: contractlar, adapterlar ve servisler
- `src/navigation`: root stack ve bottom tabs
- `src/screens`: splash, verification, dashboard, live, events
- `src/store`: app state
- `src/components`: ortak UI parcaciklari
