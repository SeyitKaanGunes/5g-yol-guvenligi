import { useEffect } from 'react';
import { useQuery } from '@tanstack/react-query';

import { aiService } from '../api';
import { useAppStore } from '../store/appStore';

export function useLiveSession(enabled = true) {
  const pushLiveEvent = useAppStore(state => state.pushLiveEvent);
  const resetLiveEvents = useAppStore(state => state.resetLiveEvents);
  const liveEvents = useAppStore(state => state.liveEvents);

  const query = useQuery({
    queryKey: ['live-session'],
    queryFn: () => aiService.getLiveSession(),
    enabled,
  });

  useEffect(() => {
    if (!enabled || !query.data?.id) {
      return;
    }

    resetLiveEvents();
    const unsubscribe = aiService.subscribeLiveEvents(query.data.id, pushLiveEvent);

    return unsubscribe;
  }, [enabled, pushLiveEvent, query.data?.id, resetLiveEvents]);

  return {
    ...query,
    liveEvents,
  };
}
