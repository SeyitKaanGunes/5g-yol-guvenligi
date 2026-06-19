export type VerificationStatus = 'verified' | 'failed';

export interface VerificationResult {
  status: VerificationStatus;
  verificationId: string;
  maskedPhone: string;
  verifiedAt: string;
  reason?: string;
}

export type QoDStatus = 'idle' | 'pending' | 'active' | 'error';

export interface QoDState {
  status: QoDStatus;
  enabled: boolean;
  profile: string;
  latencyMs: number;
  bandwidthMbps: number;
  updatedAt: string;
  message?: string;
}

export interface LiveSession {
  id: string;
  cameraLabel: string;
  regionLabel: string;
  streamUrl: string;
  protocol: 'hls';
  startedAt: string;
}

export interface DashboardSummary {
  detections24h: number;
  riskScore: number;
  streamQualityPct: number;
  latencyMs: number;
  qodState: QoDState;
  activeSession: LiveSession | null;
}

export interface BoundingBox {
  x: number;
  y: number;
  width: number;
  height: number;
}

export type DetectionType =
  | 'vehicle'
  | 'plate'
  | 'speed'
  | 'lane_drift'
  | 'fatigue'
  | 'phone_use'
  | 'smoking'
  | 'helmet_violation'
  | 'hazard';

export type DetectionSeverity = 'low' | 'medium' | 'high' | 'critical';

export interface DetectionEvent {
  id: string;
  ts: string;
  type: DetectionType;
  severity: DetectionSeverity;
  confidence: number;
  label: 'vehicle';
  bbox?: BoundingBox;
  vehicleClass?: string;
  vehicleType?: string;
  vehicleTypeLabel?: string;
  vehicleTypeConfidence?: number;
  vehicleTypeRawLabel?: string;
  vehicleTypeModel?: string;
  riderDetected?: boolean;
  helmetStatus?: string;
  helmetConfidence?: number;
  helmetLabel?: string;
  helmetModel?: string;
  plateText?: string;
  speedKmh?: number;
  riskScore?: number;
  details?: string;
  cameraLabel?: string;
}
