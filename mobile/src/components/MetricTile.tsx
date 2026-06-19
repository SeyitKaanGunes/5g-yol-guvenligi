import React from 'react';
import { StyleSheet, Text, View } from 'react-native';
import type { LucideIcon } from 'lucide-react-native';

import { colors, radii, shadows, typography } from '../theme/tokens';

interface MetricTileProps {
  title: string;
  value: string;
  helper?: string;
  icon: LucideIcon;
}

function MetricTile({ title, value, helper, icon: Icon }: MetricTileProps) {
  return (
    <View style={styles.tile}>
      <View style={styles.header}>
        <Text numberOfLines={2} style={styles.title}>
          {title}
        </Text>
        <View style={styles.iconWrap}>
          <Icon color={colors.primary} size={18} />
        </View>
      </View>
      <View style={styles.body}>
        <Text adjustsFontSizeToFit minimumFontScale={0.8} numberOfLines={1} style={styles.value}>
          {value}
        </Text>
        {helper ? (
          <Text numberOfLines={2} style={styles.helper}>
            {helper}
          </Text>
        ) : null}
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  tile: {
    flex: 1,
    minHeight: 132,
    backgroundColor: colors.panel,
    borderRadius: radii.md,
    padding: 16,
    borderWidth: 1,
    borderColor: colors.divider,
    ...shadows.soft,
  },
  header: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'flex-start',
    marginBottom: 14,
  },
  iconWrap: {
    width: 38,
    height: 38,
    borderRadius: 19,
    backgroundColor: colors.accentSoft,
    justifyContent: 'center',
    alignItems: 'center',
  },
  title: {
    ...typography.caption,
    color: colors.textSoft,
    flex: 1,
    marginRight: 10,
  },
  body: {
    gap: 4,
  },
  value: {
    ...typography.headline,
    color: colors.text,
  },
  helper: {
    ...typography.micro,
    color: colors.textMuted,
    flexShrink: 1,
    lineHeight: 16,
  },
});

export default MetricTile;
