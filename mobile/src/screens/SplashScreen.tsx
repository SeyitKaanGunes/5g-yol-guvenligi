import React, { useEffect, useMemo, useRef } from 'react';
import {
  Animated,
  Easing,
  StyleSheet,
  Text,
  View,
} from 'react-native';
import LinearGradient from 'react-native-linear-gradient';
import { ShieldCheck, Sparkles, WifiHigh } from 'lucide-react-native';
import type { NativeStackScreenProps } from '@react-navigation/native-stack';

import type { RootStackParamList } from '../navigation/RootNavigator';
import { useBootstrap } from '../hooks/useBootstrap';
import { colors, gradientStops, radii, spacing, typography } from '../theme/tokens';
import { useAppStore } from '../store/appStore';

type Props = NativeStackScreenProps<RootStackParamList, 'Splash'>;

function SplashScreen({ navigation }: Props) {
  const bootstrap = useBootstrap();
  const bootstrapStatus = useAppStore(state => state.bootstrapStatus);
  const pulse = useRef(new Animated.Value(0)).current;

  useEffect(() => {
    const animation = Animated.loop(
      Animated.sequence([
        Animated.timing(pulse, {
          toValue: 1,
          duration: 2400,
          easing: Easing.inOut(Easing.cubic),
          useNativeDriver: true,
        }),
        Animated.timing(pulse, {
          toValue: 0,
          duration: 2400,
          easing: Easing.inOut(Easing.cubic),
          useNativeDriver: true,
        }),
      ]),
    );

    animation.start();

    return () => animation.stop();
  }, [pulse]);

  useEffect(() => {
    let isMounted = true;

    bootstrap().then(hasSession => {
      if (!isMounted) {
        return;
      }

      navigation.reset({
        index: 0,
        routes: [{ name: hasSession ? 'MainTabs' : 'Verification' }],
      });
    });

    return () => {
      isMounted = false;
    };
  }, [bootstrap, navigation]);

  const glowStyle = useMemo(
    () => ({
      transform: [
        {
          scale: pulse.interpolate({
            inputRange: [0, 1],
            outputRange: [0.92, 1.08],
          }),
        },
      ],
      opacity: pulse.interpolate({
        inputRange: [0, 1],
        outputRange: [0.2, 0.45],
      }),
    }),
    [pulse],
  );

  return (
    <LinearGradient colors={gradientStops.splash} style={styles.root}>
      <Animated.View style={[styles.ambientOrb, styles.ambientLeft, glowStyle]} />
      <Animated.View style={[styles.ambientOrb, styles.ambientRight, glowStyle]} />

      <View style={styles.topBlock}>
        <View style={styles.brandChip}>
          <ShieldCheck color={colors.primary} size={32} strokeWidth={2.2} />
        </View>
        <Text style={styles.brand}>Soft-Tech Safety</Text>
        <Text style={styles.subtitle}>
          5G destekli yol güvenliği katmanı şimdi canlı oturum için hazırlanıyor.
        </Text>
      </View>

      <View style={styles.visualCard}>
        <View style={styles.visualInner}>
          <View style={styles.line} />
          <View style={styles.scanChip}>
            <Sparkles color={colors.primary} size={14} />
            <Text style={styles.scanText}>AI ENVIRONMENT SCAN</Text>
          </View>
          <View style={styles.line} />
        </View>
      </View>

      <View style={styles.bottomBlock}>
        <View style={styles.statusRow}>
          <View style={styles.statusItem}>
            <View style={styles.dot} />
            <View>
              <Text style={styles.statusLabel}>5G Connected</Text>
              <Text style={styles.statusValue}>Ultra-Low Latency</Text>
            </View>
          </View>
          <View style={styles.statusItem}>
            <WifiHigh color={colors.primary} size={18} />
            <View>
              <Text style={styles.statusLabel}>System Active</Text>
              <Text style={styles.statusValue}>AI Core Safe / Mock</Text>
            </View>
          </View>
        </View>
        <Text style={styles.loading}>
          {bootstrapStatus === 'loading'
            ? 'Oturum kontrol ediliyor...'
            : 'Hazırlanıyor...'}
        </Text>
      </View>
    </LinearGradient>
  );
}

const styles = StyleSheet.create({
  root: {
    flex: 1,
    paddingHorizontal: 28,
    paddingVertical: 44,
    justifyContent: 'space-between',
    overflow: 'hidden',
  },
  ambientOrb: {
    position: 'absolute',
    width: 280,
    height: 280,
    borderRadius: 140,
    backgroundColor: '#C9D9E8',
  },
  ambientLeft: {
    top: -70,
    left: -90,
  },
  ambientRight: {
    bottom: -90,
    right: -80,
    backgroundColor: '#E2EBF3',
  },
  topBlock: {
    alignItems: 'center',
    marginTop: 32,
    gap: spacing.md,
  },
  brandChip: {
    width: 96,
    height: 96,
    borderRadius: 32,
    justifyContent: 'center',
    alignItems: 'center',
    backgroundColor: colors.surface,
    borderWidth: 1,
    borderColor: colors.border,
  },
  brand: {
    ...typography.poster,
    color: colors.primary,
    textAlign: 'center',
  },
  subtitle: {
    ...typography.body,
    color: colors.textMuted,
    textAlign: 'center',
    maxWidth: 320,
  },
  visualCard: {
    alignSelf: 'stretch',
    minHeight: 320,
    borderRadius: 40,
    backgroundColor: 'rgba(255,255,255,0.64)',
    borderWidth: 1,
    borderColor: 'rgba(255,255,255,0.75)',
    justifyContent: 'center',
    alignItems: 'center',
    padding: 24,
  },
  visualInner: {
    width: '100%',
    flexDirection: 'row',
    alignItems: 'center',
    gap: 12,
  },
  line: {
    flex: 1,
    height: 1,
    backgroundColor: '#D0DCE8',
  },
  scanChip: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 8,
    paddingHorizontal: 16,
    paddingVertical: 12,
    backgroundColor: 'rgba(255,255,255,0.82)',
    borderRadius: radii.pill,
  },
  scanText: {
    ...typography.micro,
    color: colors.primary,
  },
  bottomBlock: {
    gap: spacing.lg,
  },
  statusRow: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    gap: spacing.md,
    borderTopWidth: 1,
    borderTopColor: 'rgba(23,33,43,0.06)',
    paddingTop: 24,
  },
  statusItem: {
    flex: 1,
    flexDirection: 'row',
    alignItems: 'center',
    gap: 10,
  },
  dot: {
    width: 10,
    height: 10,
    borderRadius: 5,
    backgroundColor: colors.primary,
  },
  statusLabel: {
    ...typography.micro,
    color: colors.text,
  },
  statusValue: {
    ...typography.micro,
    color: colors.primary,
  },
  loading: {
    ...typography.body,
    color: colors.textSoft,
    textAlign: 'center',
  },
});

export default SplashScreen;
