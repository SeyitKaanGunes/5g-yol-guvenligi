import type {
  DashboardSummary,
  DetectionEvent,
  LiveSession,
} from '../contracts';
import type { AiService } from './ai';

const SAMPLE_STREAM =
  'https://test-streams.mux.dev/x36xhzz/x36xhzz.m3u8';

function minutesAgo(minutes: number) {
  return new Date(Date.now() - minutes * 60_000).toISOString();
}

const liveSession: LiveSession = {
  id: 'session-istanbul-001',
  cameraLabel: 'CAM_01 / Kuzey Şerit',
  regionLabel: 'İstanbul Kuzey Koridoru',
  streamUrl: SAMPLE_STREAM,
  protocol: 'hls',
  startedAt: minutesAgo(18),
};

const eventHistory: DetectionEvent[] = [
  {
    id: 'evt-01',
    ts: minutesAgo(2),
    type: 'hazard',
    severity: 'high',
    confidence: 0.94,
    label: 'vehicle',
    riskScore: 0.66,
    speedKmh: 78,
    details: 'Ön araç ani fren davranışı gösterdi.',
    cameraLabel: liveSession.cameraLabel,
  },
  {
    id: 'evt-02',
    ts: minutesAgo(4),
    type: 'lane_drift',
    severity: 'medium',
    confidence: 0.89,
    label: 'vehicle',
    riskScore: 0.38,
    speedKmh: 74,
    details: 'Araç şerit merkezinden dışa kaydı.',
    cameraLabel: liveSession.cameraLabel,
  },
  {
    id: 'evt-03',
    ts: minutesAgo(7),
    type: 'plate',
    severity: 'low',
    confidence: 0.97,
    label: 'vehicle',
    plateText: '34 ABC 204',
    details: 'Plaka yüksek güven ile çözüldü.',
    cameraLabel: liveSession.cameraLabel,
  },
  {
    id: 'evt-04',
    ts: minutesAgo(10),
    type: 'speed',
    severity: 'medium',
    confidence: 0.91,
    label: 'vehicle',
    speedKmh: 84,
    riskScore: 0.42,
    details: 'Hız, referans koridorda tavsiye aralığın üzerine çıktı.',
    cameraLabel: liveSession.cameraLabel,
  },
  {
    id: 'evt-05',
    ts: minutesAgo(14),
    type: 'vehicle',
    severity: 'low',
    confidence: 0.99,
    label: 'vehicle',
    bbox: { x: 0.31, y: 0.34, width: 0.28, height: 0.36 },
    vehicleClass: 'car',
    vehicleType: 'car',
    vehicleTypeLabel: 'Car',
    vehicleTypeConfidence: 0.86,
    vehicleTypeRawLabel: 'Car',
    vehicleTypeModel: 'yolo-coco',
    details: 'Ana takip nesnesi yeniden kilitlendi.',
    cameraLabel: liveSession.cameraLabel,
  },
];

const liveScript: DetectionEvent[] = [
  {
    id: 'live-01',
    ts: new Date().toISOString(),
    type: 'vehicle',
    severity: 'low',
    confidence: 0.98,
    label: 'vehicle',
    bbox: { x: 0.34, y: 0.32, width: 0.28, height: 0.38 },
    vehicleClass: 'car',
    vehicleType: 'car',
    vehicleTypeLabel: 'Car',
    vehicleTypeConfidence: 0.86,
    vehicleTypeRawLabel: 'Car',
    vehicleTypeModel: 'yolo-coco',
    speedKmh: 72,
    riskScore: 0.21,
    details: 'Birincil araç takipte.',
    cameraLabel: liveSession.cameraLabel,
  },
  {
    id: 'live-02',
    ts: new Date().toISOString(),
    type: 'plate',
    severity: 'low',
    confidence: 0.93,
    label: 'vehicle',
    bbox: { x: 0.41, y: 0.55, width: 0.1, height: 0.08 },
    plateText: '34 ABC 204',
    details: 'Plaka doğrulama katmanı yenilendi.',
    cameraLabel: liveSession.cameraLabel,
  },
  {
    id: 'live-03',
    ts: new Date().toISOString(),
    type: 'hazard',
    severity: 'high',
    confidence: 0.92,
    label: 'vehicle',
    bbox: { x: 0.3, y: 0.32, width: 0.29, height: 0.38 },
    speedKmh: 76,
    riskScore: 0.68,
    details: 'Ön teker çizgisinde keskin yön düzeltmesi algılandı.',
    cameraLabel: liveSession.cameraLabel,
  },
  {
    id: 'live-04',
    ts: new Date().toISOString(),
    type: 'speed',
    severity: 'medium',
    confidence: 0.9,
    label: 'vehicle',
    bbox: { x: 0.35, y: 0.31, width: 0.27, height: 0.37 },
    speedKmh: 81,
    riskScore: 0.44,
    details: 'Hız örneği güncellendi.',
    cameraLabel: liveSession.cameraLabel,
  },
];

function stampEvent(event: DetectionEvent, index: number): DetectionEvent {
  return {
    ...event,
    id: `${event.id}-${Date.now()}-${index}`,
    ts: new Date().toISOString(),
  };
}

export class MockAiService implements AiService {
  async getDashboard(): Promise<DashboardSummary> {
    return {
      detections24h: 1284,
      riskScore: 0.18,
      streamQualityPct: 98,
      latencyMs: 14,
      qodState: {
        status: 'idle',
        enabled: false,
        profile: 'Best Effort',
        latencyMs: 24,
        bandwidthMbps: 140,
        updatedAt: new Date().toISOString(),
      },
      activeSession: liveSession,
    };
  }

  async getLiveSession(): Promise<LiveSession | null> {
    return liveSession;
  }

  async getEventHistory(): Promise<DetectionEvent[]> {
    return [...eventHistory].sort((a, b) => (a.ts < b.ts ? 1 : -1));
  }

  subscribeLiveEvents(
    sessionId: string,
    onEvent: (event: DetectionEvent) => void,
  ): () => void {
    if (!sessionId) {
      return () => {};
    }

    let cursor = 0;
    const timer = setInterval(() => {
      const event = liveScript[cursor % liveScript.length];
      const next = stampEvent(event!, cursor);
      onEvent(next);
      cursor += 1;
    }, 1800);

    return () => clearInterval(timer);
  }
}
