import type {
  DashboardSummary,
  DetectionEvent,
  LiveSession,
} from '../contracts';

export interface AiService {
  getDashboard(): Promise<DashboardSummary>;
  getLiveSession(): Promise<LiveSession | null>;
  getEventHistory(): Promise<DetectionEvent[]>;
  subscribeLiveEvents(
    sessionId: string,
    onEvent: (event: DetectionEvent) => void,
  ): () => void;
}
