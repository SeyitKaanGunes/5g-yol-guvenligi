import type { QoDState } from '../contracts';

export interface QoDAdapter {
  enable(sessionId: string, reason: string): Promise<QoDState>;
  disable(sessionId: string): Promise<QoDState>;
}

function wait(ms: number) {
  return new Promise<void>(resolve => setTimeout(resolve, ms));
}

export class MockQoDAdapter implements QoDAdapter {
  async enable(sessionId: string, reason: string): Promise<QoDState> {
    await wait(900);

    return {
      status: 'active',
      enabled: true,
      profile: reason ? 'A1 Priority Slice' : 'A1',
      latencyMs: 12,
      bandwidthMbps: 500,
      updatedAt: new Date().toISOString(),
    };
  }

  async disable(sessionId: string): Promise<QoDState> {
    await wait(700);

    return {
      status: 'idle',
      enabled: false,
      profile: sessionId ? 'Best Effort' : 'Standby',
      latencyMs: 24,
      bandwidthMbps: 140,
      updatedAt: new Date().toISOString(),
    };
  }
}

export class RemoteQoDAdapter implements QoDAdapter {
  constructor(private readonly baseUrl: string) {}

  async enable(sessionId: string, reason: string): Promise<QoDState> {
    const response = await fetch(`${this.baseUrl}/qod/enable`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({ sessionId, reason }),
    });

    if (!response.ok) {
      throw new Error('QoD aktivasyonu başarısız oldu.');
    }

    return (await response.json()) as QoDState;
  }

  async disable(sessionId: string): Promise<QoDState> {
    const response = await fetch(`${this.baseUrl}/qod/disable`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({ sessionId }),
    });

    if (!response.ok) {
      throw new Error('QoD kapatma isteği başarısız oldu.');
    }

    return (await response.json()) as QoDState;
  }
}

export class AutoQoDAdapter implements QoDAdapter {
  constructor(
    private readonly remote: QoDAdapter,
    private readonly fallback: QoDAdapter,
  ) {}

  async enable(sessionId: string, reason: string): Promise<QoDState> {
    try {
      return await this.remote.enable(sessionId, reason);
    } catch {
      return this.fallback.enable(sessionId, reason);
    }
  }

  async disable(sessionId: string): Promise<QoDState> {
    try {
      return await this.remote.disable(sessionId);
    } catch {
      return this.fallback.disable(sessionId);
    }
  }
}
