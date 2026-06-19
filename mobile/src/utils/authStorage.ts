import * as Keychain from 'react-native-keychain';

import type { VerificationResult } from '../api/contracts';

const VERIFICATION_SERVICE = 'com.softtech.safety.verification';

export async function saveVerification(
  verification: VerificationResult,
): Promise<void> {
  await Keychain.setGenericPassword('verification', JSON.stringify(verification), {
    service: VERIFICATION_SERVICE,
  });
}

export async function loadVerification(): Promise<VerificationResult | null> {
  const credentials = await Keychain.getGenericPassword({
    service: VERIFICATION_SERVICE,
  });

  if (!credentials) {
    return null;
  }

  return JSON.parse(credentials.password) as VerificationResult;
}

export async function clearVerificationStorage(): Promise<void> {
  await Keychain.resetGenericPassword({ service: VERIFICATION_SERVICE });
}
