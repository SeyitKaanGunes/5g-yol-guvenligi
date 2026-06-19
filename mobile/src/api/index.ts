import { appConfig } from './config';
import {
  AutoNumberVerificationAdapter,
  MockNumberVerificationAdapter,
  RemoteNumberVerificationAdapter,
} from './adapters/numberVerification';
import { AutoQoDAdapter, MockQoDAdapter, RemoteQoDAdapter } from './adapters/qod';
import { AutoAiService } from './services/autoAiService';
import { MockAiService } from './services/mockAiService';
import { RemoteAiService } from './services/remoteAiService';

const mockNumberVerificationAdapter = new MockNumberVerificationAdapter();
const remoteNumberVerificationAdapter = new RemoteNumberVerificationAdapter(
  appConfig.networkBaseUrl,
);

const mockQodAdapter = new MockQoDAdapter();
const remoteQodAdapter = new RemoteQoDAdapter(appConfig.networkBaseUrl);

const mockAi = new MockAiService();
const remoteAi = new RemoteAiService(appConfig.aiBaseUrl, appConfig.aiWsUrl);

export const numberVerificationAdapter =
  appConfig.serviceMode === 'mock'
    ? mockNumberVerificationAdapter
    : appConfig.serviceMode === 'remote'
      ? remoteNumberVerificationAdapter
      : new AutoNumberVerificationAdapter(
          remoteNumberVerificationAdapter,
          mockNumberVerificationAdapter,
        );

export const qodAdapter =
  appConfig.serviceMode === 'mock'
    ? mockQodAdapter
    : appConfig.serviceMode === 'remote'
      ? remoteQodAdapter
      : new AutoQoDAdapter(remoteQodAdapter, mockQodAdapter);

export const aiService =
  appConfig.serviceMode === 'mock'
    ? mockAi
    : appConfig.serviceMode === 'remote'
      ? remoteAi
      : new AutoAiService(remoteAi, mockAi);
