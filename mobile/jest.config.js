module.exports = {
  preset: 'react-native',
  setupFilesAfterEnv: ['<rootDir>/jest.setup.ts'],
  transformIgnorePatterns: [
    'node_modules/(?!(@react-native|react-native|@react-navigation|react-native-reanimated|react-native-linear-gradient|react-native-safe-area-context|react-native-gesture-handler|react-native-keychain|react-native-video|lucide-react-native)/)',
  ],
};
