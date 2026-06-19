import { useMutation, useQueryClient } from '@tanstack/react-query';

import { qodAdapter } from '../api';
import type { QoDState } from '../api/contracts';
import { useAppStore } from '../store/appStore';

export function useQodToggle(sessionId?: string, currentState?: QoDState) {
  const queryClient = useQueryClient();
  const setQodOverride = useAppStore(state => state.setQodOverride);

  return useMutation({
    mutationFn: async (nextEnabled: boolean) => {
      if (!sessionId) {
        throw new Error('Aktif oturum bulunamadı.');
      }

      return nextEnabled
        ? qodAdapter.enable(sessionId, 'live_priority_vehicle_scan')
        : qodAdapter.disable(sessionId);
    },
    onMutate: async nextEnabled => {
      setQodOverride({
        status: 'pending',
        enabled: nextEnabled,
        profile: nextEnabled ? 'A1 Priority Slice' : 'Best Effort',
        latencyMs: nextEnabled ? 12 : currentState?.latencyMs ?? 24,
        bandwidthMbps: nextEnabled ? 500 : currentState?.bandwidthMbps ?? 140,
        updatedAt: new Date().toISOString(),
        message: 'Şebeke profili güncelleniyor.',
      });
    },
    onSuccess: async result => {
      setQodOverride(result);
      await queryClient.invalidateQueries({ queryKey: ['dashboard-summary'] });
    },
    onError: async () => {
      setQodOverride(currentState ?? null);
      await queryClient.invalidateQueries({ queryKey: ['dashboard-summary'] });
    },
  });
}
