import { Platform, TextStyle, ViewStyle } from 'react-native';

export const colors = {
  background: '#EEF3F7',
  surface: '#FFFFFF',
  surfaceMuted: '#E9EFF5',
  surfaceStrong: '#D8E1EA',
  panel: 'rgba(255, 255, 255, 0.94)',
  panelSoft: '#F5F8FB',
  primary: '#1E2C3A',
  primaryStrong: '#11202E',
  secondary: '#5C6F83',
  tertiary: '#CCD8E5',
  accent: '#6F8FFF',
  accentSoft: '#E1E8FF',
  accentMuted: '#B7C7F6',
  liveSurface: '#111A24',
  liveRaised: '#1A2632',
  text: '#17212B',
  textMuted: '#5A6876',
  textSoft: '#8794A2',
  success: '#1F9D6A',
  successSoft: '#EAF7F0',
  warning: '#D8952E',
  warningSoft: '#FFF4E5',
  danger: '#D05656',
  dangerSoft: '#FFF1EF',
  border: '#D7DFE7',
  divider: '#E7ECF1',
  shadow: 'rgba(17, 27, 38, 0.08)',
  overlay: 'rgba(9, 16, 25, 0.42)',
};

export const spacing = {
  xs: 6,
  sm: 10,
  md: 16,
  lg: 20,
  xl: 28,
  xxl: 40,
};

export const radii = {
  sm: 12,
  md: 20,
  lg: 28,
  xl: 36,
  pill: 999,
};

const displayFamily = Platform.select({
  ios: 'System',
  android: 'sans-serif-medium',
  default: 'System',
});

const bodyFamily = Platform.select({
  ios: 'System',
  android: 'sans-serif',
  default: 'System',
});

export const typography = {
  poster: {
    fontSize: 40,
    lineHeight: 44,
    fontWeight: '800',
    letterSpacing: -1.2,
    fontFamily: displayFamily,
  } satisfies TextStyle,
  headline: {
    fontSize: 28,
    lineHeight: 32,
    fontWeight: '800',
    letterSpacing: -0.8,
    fontFamily: displayFamily,
  } satisfies TextStyle,
  title: {
    fontSize: 21,
    lineHeight: 26,
    fontWeight: '700',
    letterSpacing: -0.4,
    fontFamily: displayFamily,
  } satisfies TextStyle,
  body: {
    fontSize: 15,
    lineHeight: 23,
    fontWeight: '500',
    fontFamily: bodyFamily,
  } satisfies TextStyle,
  caption: {
    fontSize: 12,
    lineHeight: 16,
    fontWeight: '600',
    letterSpacing: 0.5,
    textTransform: 'uppercase',
    fontFamily: bodyFamily,
  } satisfies TextStyle,
  micro: {
    fontSize: 11,
    lineHeight: 14,
    fontWeight: '600',
    fontFamily: bodyFamily,
  } satisfies TextStyle,
};

export const shadows = {
  floating: {
    shadowColor: colors.shadow,
    shadowOffset: { width: 0, height: 18 },
    shadowOpacity: 1,
    shadowRadius: 34,
    elevation: 14,
  } satisfies ViewStyle,
  soft: {
    shadowColor: colors.shadow,
    shadowOffset: { width: 0, height: 10 },
    shadowOpacity: 1,
    shadowRadius: 24,
    elevation: 6,
  } satisfies ViewStyle,
};

export const gradientStops = {
  primary: ['#162432', '#40586F'],
  splash: ['#FAFBFD', '#E5EDF4', '#EEF3F7'],
};
