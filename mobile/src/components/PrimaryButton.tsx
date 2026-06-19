import React from 'react';
import {
  ActivityIndicator,
  StyleSheet,
  Text,
  TouchableOpacity,
  TouchableOpacityProps,
  View,
} from 'react-native';
import LinearGradient from 'react-native-linear-gradient';
import type { LucideIcon } from 'lucide-react-native';

import { colors, gradientStops, radii, shadows, typography } from '../theme/tokens';

interface PrimaryButtonProps extends TouchableOpacityProps {
  label: string;
  icon?: LucideIcon;
  loading?: boolean;
}

function PrimaryButton({
  label,
  icon: Icon,
  loading,
  disabled,
  style,
  ...props
}: PrimaryButtonProps) {
  return (
    <TouchableOpacity
      activeOpacity={0.88}
      disabled={disabled || loading}
      style={[styles.touchable, style]}
      {...props}>
      <LinearGradient
        colors={gradientStops.primary}
        start={{ x: 0, y: 0 }}
        end={{ x: 1, y: 1 }}
        style={[
          styles.shell,
          disabled || loading ? styles.disabled : undefined,
        ]}>
        {loading ? (
          <ActivityIndicator color={colors.surface} />
        ) : (
          <View style={styles.content}>
            {Icon ? <Icon color={colors.surface} size={18} /> : null}
            <Text
              adjustsFontSizeToFit
              minimumFontScale={0.82}
              numberOfLines={1}
              style={styles.label}>
              {label}
            </Text>
          </View>
        )}
      </LinearGradient>
    </TouchableOpacity>
  );
}

const styles = StyleSheet.create({
  touchable: {
    width: '100%',
  },
  shell: {
    borderRadius: radii.md,
    minHeight: 58,
    justifyContent: 'center',
    alignItems: 'center',
    paddingHorizontal: 22,
    ...shadows.soft,
  },
  disabled: {
    opacity: 0.55,
  },
  content: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 10,
    width: '100%',
    justifyContent: 'center',
  },
  label: {
    ...typography.body,
    color: colors.surface,
    fontWeight: '800',
    flexShrink: 1,
    textAlign: 'center',
  },
});

export default PrimaryButton;
