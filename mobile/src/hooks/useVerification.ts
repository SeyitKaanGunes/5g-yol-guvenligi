import { useMutation } from '@tanstack/react-query';

import { numberVerificationAdapter } from '../api';
import { saveVerification } from '../utils/authStorage';
import { useAppStore } from '../store/appStore';

export function useVerification() {
  const setVerification = useAppStore(state => state.setVerification);

  return useMutation({
    mutationFn: async (phoneNumber: string) => {
      const result = await numberVerificationAdapter.verify(phoneNumber);

      if (result.status !== 'verified') {
        throw new Error(result.reason ?? 'Numara doğrulaması başarısız oldu.');
      }

      return result;
    },
    onSuccess: async result => {
      await saveVerification(result);
      setVerification(result);
    },
  });
}
