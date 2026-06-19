import { create } from 'zustand';

import type { DetectionEvent, QoDState, VerificationResult } from '../api/contracts';

type BootstrapStatus = 'idle' | 'loading' | 'ready';

interface AppState {
  bootstrapStatus: BootstrapStatus;
  verification: VerificationResult | null;
  qodOverride: QoDState | null;
  liveEvents: DetectionEvent[];
  setBootstrapStatus: (status: BootstrapStatus) => void;
  setVerification: (verification: VerificationResult | null) => void;
  setQodOverride: (qodState: QoDState | null) => void;
  pushLiveEvent: (event: DetectionEvent) => void;
  resetLiveEvents: () => void;
}

export const useAppStore = create<AppState>(set => ({
  bootstrapStatus: 'idle',
  verification: null,
  qodOverride: null,
  liveEvents: [],
  setBootstrapStatus: status => set({ bootstrapStatus: status }),
  setVerification: verification => set({ verification }),
  setQodOverride: qodOverride => set({ qodOverride }),
  pushLiveEvent: event =>
    set(state => ({
      liveEvents: [event, ...state.liveEvents].slice(0, 24),
    })),
  resetLiveEvents: () => set({ liveEvents: [] }),
}));
