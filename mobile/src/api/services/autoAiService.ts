import type {
  DashboardSummary,
  DetectionEvent,
  LiveSession,
} from '../contracts';
import type { AiService } from './ai';

export class AutoAiService implements AiService {
  constructor(
    private readonly remote: AiService,
    private readonly fallback: AiService,
  ) {}

  async getDashboard(): Promise<DashboardSummary> {
    try {
      return await this.remote.getDashboard();
    } catch {
      return this.fallback.getDashboard();
    }
  }

  async getLiveSession(): Promise<LiveSession | null> {
    try {
      return await this.remote.getLiveSession();
    } catch {
      return this.fallback.getLiveSession();
    }
  }

  async getEventHistory(): Promise<DetectionEvent[]> {
    try {
      return await this.remote.getEventHistory();
    } catch {
      return this.fallback.getEventHistory();
    }
  }

  subscribeLiveEvents(
    sessionId: string,
    onEvent: (event: DetectionEvent) => void,
  ): () => void {
    let disposed = false;
    let fallbackUnsubscribe: (() => void) | null = null;
    let socket: WebSocket | null = null;
    let receivedRemoteEvent = false;

    const startFallback = () => {
      if (disposed || fallbackUnsubscribe) {
        return;
      }
      fallbackUnsubscribe = this.fallback.subscribeLiveEvents(sessionId, onEvent);
    };

    try {
      socket = new WebSocket(
        `${(this.remote as { wsUrl?: string }).wsUrl ?? ''}/sessions/${sessionId}/events`,
      );

      const fallbackTimer = setTimeout(() => {
        if (!receivedRemoteEvent) {
          try {
            socket?.close();
          } catch {
            // no-op
          }
          startFallback();
        }
      }, 1500);

      socket.onmessage = message => {
        receivedRemoteEvent = true;
        clearTimeout(fallbackTimer);
        const payload = JSON.parse(message.data as string) as DetectionEvent;
        onEvent(payload);
      };
      socket.onerror = () => {
        clearTimeout(fallbackTimer);
        startFallback();
      };
      socket.onclose = () => {
        clearTimeout(fallbackTimer);
        if (!receivedRemoteEvent) {
          startFallback();
        }
      };

      return () => {
        disposed = true;
        clearTimeout(fallbackTimer);
        try {
          socket?.close();
        } catch {
          // no-op
        }
        fallbackUnsubscribe?.();
      };
    } catch {
      startFallback();
      return () => {
        disposed = true;
        fallbackUnsubscribe?.();
      };
    }
  }
}
