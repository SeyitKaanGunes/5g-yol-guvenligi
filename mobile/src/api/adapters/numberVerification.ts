import type { VerificationResult } from '../contracts';

import { maskPhone } from '../../utils/format';

export interface NumberVerificationAdapter {
  verify(phoneNumber: string): Promise<VerificationResult>;
}

function wait(ms: number) {
  return new Promise<void>(resolve => setTimeout(resolve, ms));
}

export class MockNumberVerificationAdapter
  implements NumberVerificationAdapter
{
  async verify(phoneNumber: string): Promise<VerificationResult> {
    const digits = phoneNumber.replace(/\D/g, '');

    await wait(1200);

    if (digits.endsWith('9999')) {
      throw new Error('Doğrulama servisi zaman aşımına uğradı.');
    }

    if (digits.endsWith('8888')) {
      throw new Error('Şebeke bağlantısı kurulamadı.');
    }

    if (digits.endsWith('0000')) {
      return {
        status: 'failed',
        verificationId: `NV-${Date.now()}`,
        maskedPhone: maskPhone(digits),
        verifiedAt: new Date().toISOString(),
        reason: 'SIM ile beyan edilen numara eşleşmedi.',
      };
    }

    return {
      status: 'verified',
      verificationId: `NV-${Date.now()}`,
      maskedPhone: maskPhone(digits),
      verifiedAt: new Date().toISOString(),
    };
  }
}

export class RemoteNumberVerificationAdapter
  implements NumberVerificationAdapter
{
  constructor(private readonly baseUrl: string) {}

  async verify(phoneNumber: string): Promise<VerificationResult> {
    const response = await fetch(`${this.baseUrl}/number-verification`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({ phoneNumber }),
    });

    if (!response.ok) {
      throw new Error('Numara doğrulama servisi yanıt vermedi.');
    }

    return (await response.json()) as VerificationResult;
  }
}

export class AutoNumberVerificationAdapter
  implements NumberVerificationAdapter
{
  constructor(
    private readonly remote: NumberVerificationAdapter,
    private readonly fallback: NumberVerificationAdapter,
  ) {}

  async verify(phoneNumber: string): Promise<VerificationResult> {
    try {
      return await selfContainedRemoteVerify(this.remote, phoneNumber);
    } catch {
      return this.fallback.verify(phoneNumber);
    }
  }
}

async function selfContainedRemoteVerify(
  adapter: NumberVerificationAdapter,
  phoneNumber: string,
) {
  return adapter.verify(phoneNumber);
}
