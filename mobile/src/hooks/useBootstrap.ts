import { useCallback } from 'react';

import { loadVerification } from '../utils/authStorage';
import { useAppStore } from '../store/appStore';

export function useBootstrap() {
  const setBootstrapStatus = useAppStore(state => state.setBootstrapStatus);
  const setVerification = useAppStore(state => state.setVerification);
  const setQodOverride = useAppStore(state => state.setQodOverride);
  const resetLiveEvents = useAppStore(state => state.resetLiveEvents);

  return useCallback(async () => {
    setBootstrapStatus('loading');

    try {
      const savedVerification = await loadVerification();
      setVerification(savedVerification);
      setQodOverride(null);
      resetLiveEvents();
      return Boolean(savedVerification);
    } finally {
      setBootstrapStatus('ready');
    }
  }, [resetLiveEvents, setBootstrapStatus, setQodOverride, setVerification]);
}
