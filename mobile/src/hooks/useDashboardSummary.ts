import { useQuery } from '@tanstack/react-query';

import { aiService } from '../api';
import { useAppStore } from '../store/appStore';

export function useDashboardSummary() {
  const qodOverride = useAppStore(state => state.qodOverride);

  return useQuery({
    queryKey: ['dashboard-summary'],
    queryFn: () => aiService.getDashboard(),
    select: summary => ({
      ...summary,
      qodState: qodOverride ?? summary.qodState,
    }),
  });
}
