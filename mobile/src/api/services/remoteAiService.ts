import type {
  DashboardSummary,
  DetectionEvent,
  LiveSession,
} from '../contracts';
import type { AiService } from './ai';

export class RemoteAiService implements AiService {
  constructor(
    private readonly baseUrl: string,
    readonly wsUrl: string,
  ) {}

  async getDashboard(): Promise<DashboardSummary> {
    const response = await fetch(`${this.baseUrl}/dashboard`);

    if (!response.ok) {
      throw new Error('Dashboard verileri alınamadı.');
    }

    return (await response.json()) as DashboardSummary;
  }

  async getLiveSession(): Promise<LiveSession | null> {
    const response = await fetch(`${this.baseUrl}/live-session`);

    if (!response.ok) {
      throw new Error('Canlı oturum alınamadı.');
    }

    return (await response.json()) as LiveSession | null;
  }

  async getEventHistory(): Promise<DetectionEvent[]> {
    const response = await fetch(`${this.baseUrl}/events`);

    if (!response.ok) {
      throw new Error('Olay geçmişi alınamadı.');
    }

    return (await response.json()) as DetectionEvent[];
  }

  subscribeLiveEvents(
    sessionId: string,
    onEvent: (event: DetectionEvent) => void,
  ): () => void {
    const socket = new WebSocket(`${this.wsUrl}/sessions/${sessionId}/events`);

    socket.onmessage = message => {
      const payload = JSON.parse(message.data as string) as DetectionEvent;
      onEvent(payload);
    };

    return () => {
      socket.close();
    };
  }
}
