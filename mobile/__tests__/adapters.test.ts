import {
  MockNumberVerificationAdapter,
} from '../src/api/adapters/numberVerification';
import { MockQoDAdapter } from '../src/api/adapters/qod';

describe('mock adapters', () => {
  it('verifies regular phone numbers', async () => {
    const adapter = new MockNumberVerificationAdapter();

    await expect(adapter.verify('05325554567')).resolves.toMatchObject({
      status: 'verified',
    });
  });

  it('returns failed status for mismatch simulations', async () => {
    const adapter = new MockNumberVerificationAdapter();
    const result = await adapter.verify('05325550000');

    expect(result.status).toBe('failed');
    expect(result.reason).toContain('eşleşmedi');
  });

  it('activates and deactivates qod', async () => {
    const adapter = new MockQoDAdapter();

    await expect(adapter.enable('session-1', 'vehicle_scan')).resolves.toMatchObject({
      enabled: true,
      status: 'active',
    });

    await expect(adapter.disable('session-1')).resolves.toMatchObject({
      enabled: false,
      status: 'idle',
    });
  });
});
