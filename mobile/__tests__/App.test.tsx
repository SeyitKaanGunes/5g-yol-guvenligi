import React from 'react';
import { render, screen } from '@testing-library/react-native';

import VerificationScreen from '../src/screens/VerificationScreen';

jest.mock('../src/utils/authStorage', () => ({
  loadVerification: jest.fn().mockResolvedValue(null),
  saveVerification: jest.fn(),
  clearVerificationStorage: jest.fn(),
}));
jest.mock('../src/hooks/useVerification', () => ({
  useVerification: () => ({
    isPending: false,
    isSuccess: false,
    isError: false,
    mutateAsync: jest.fn(),
  }),
}));

describe('verification screen', () => {
  it('renders the silent verification entrypoint', () => {
    render(
      <VerificationScreen
        navigation={{ reset: jest.fn() } as never}
        route={{ key: 'Verification', name: 'Verification' }}
      />,
    );

    expect(screen.getByText('Numaranı sessizce doğrula')).toBeOnTheScreen();
    expect(screen.getByText('Sessiz doğrulamayı başlat')).toBeOnTheScreen();
  });
});
