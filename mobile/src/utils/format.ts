import type { DetectionEvent, DetectionSeverity } from '../api/contracts';

export function maskPhone(phoneNumber: string) {
  const digits = phoneNumber.replace(/\D/g, '');
  if (digits.length < 4) {
    return digits;
  }

  const head = digits.slice(0, 3);
  const tail = digits.slice(-2);

  return `${head} ••• •• ${tail}`;
}

export function formatPercent(value: number) {
  return `${Math.round(value)}%`;
}

export function formatLatency(value: number) {
  return `${Math.round(value)} ms`;
}

export function formatBandwidth(value: number) {
  return `${Math.round(value)} Mbps`;
}

export function formatTime(ts: string) {
  return new Intl.DateTimeFormat('tr-TR', {
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
  }).format(new Date(ts));
}

export function formatDateLabel(ts: string) {
  return new Intl.DateTimeFormat('tr-TR', {
    day: '2-digit',
    month: 'short',
    hour: '2-digit',
    minute: '2-digit',
  }).format(new Date(ts));
}

export function riskLabel(score: number) {
  if (score >= 0.72) {
    return 'Kritik';
  }
  if (score >= 0.48) {
    return 'Yüksek';
  }
  if (score >= 0.24) {
    return 'Orta';
  }
  return 'Düşük';
}

export function severityLabel(severity: DetectionSeverity) {
  switch (severity) {
    case 'critical':
      return 'Kritik';
    case 'high':
      return 'Yüksek';
    case 'medium':
      return 'Orta';
    default:
      return 'Düşük';
  }
}

export function vehicleTypeLabel(event?: DetectionEvent | null) {
  if (!event) {
    return 'Araç';
  }
  if (event.vehicleTypeLabel) {
    return event.vehicleTypeLabel;
  }
  if (event.vehicleType) {
    return event.vehicleType.replace(/_/g, ' ').replace(/\b\w/g, item => item.toUpperCase());
  }
  if (event.vehicleClass) {
    return event.vehicleClass.replace(/_/g, ' ').replace(/\b\w/g, item => item.toUpperCase());
  }
  return 'Araç';
}

export function detectionLabel(event: DetectionEvent) {
  const map: Record<DetectionEvent['type'], string> = {
    vehicle: 'Araç',
    plate: 'Plaka',
    speed: 'Hız',
    lane_drift: 'Şerit İhlali',
    fatigue: 'Yorgunluk',
    phone_use: 'Telefon Kullanımı',
    smoking: 'Sigara',
    helmet_violation: 'Kask İhlali',
    hazard: 'Risk Olayı',
  };

  if (event.type === 'vehicle') {
    return vehicleTypeLabel(event);
  }

  return map[event.type] ?? 'Tespit';
}
