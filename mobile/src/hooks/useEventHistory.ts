import { useQuery } from '@tanstack/react-query';

import { aiService } from '../api';

export function useEventHistory() {
  return useQuery({
    queryKey: ['event-history'],
    queryFn: () => aiService.getEventHistory(),
  });
}
