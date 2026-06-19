import React, { PropsWithChildren } from 'react';
import { StyleProp, StyleSheet, View, ViewStyle } from 'react-native';

import { colors, radii, shadows } from '../theme/tokens';

interface GlassPanelProps extends PropsWithChildren {
  style?: StyleProp<ViewStyle>;
}

function GlassPanel({ children, style }: GlassPanelProps) {
  return <View style={[styles.panel, style]}>{children}</View>;
}

const styles = StyleSheet.create({
  panel: {
    backgroundColor: colors.panel,
    borderRadius: radii.lg,
    borderWidth: 1,
    borderColor: colors.divider,
    padding: 20,
    ...shadows.soft,
  },
});

export default GlassPanel;
