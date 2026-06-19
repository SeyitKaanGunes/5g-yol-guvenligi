import { Platform } from 'react-native';

const backendHost = Platform.select({
  android: '10.0.2.2',
  default: '127.0.0.1',
});

export const appConfig = {
  serviceMode: 'remote' as 'mock' | 'remote' | 'auto',
  aiBaseUrl: `http://${backendHost}:8000/api`,
  aiWsUrl: `ws://${backendHost}:8000/live`,
  networkBaseUrl: `http://${backendHost}:8000/api`,
};
