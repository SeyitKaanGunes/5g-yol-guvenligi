import React from 'react';
import { Pressable, StyleSheet, Text, View } from 'react-native';

import { colors, radii, typography } from '../theme/tokens';

interface SegmentedOption<T extends string> {
  label: string;
  value: T;
}

interface SegmentedControlProps<T extends string> {
  value: T;
  options: Array<SegmentedOption<T>>;
  onChange: (value: T) => void;
}

function SegmentedControl<T extends string>({
  value,
  options,
  onChange,
}: SegmentedControlProps<T>) {
  return (
    <View style={styles.shell}>
      {options.map(option => {
        const isActive = option.value === value;

        return (
          <Pressable
            key={option.value}
            onPress={() => onChange(option.value)}
            style={[styles.option, isActive ? styles.activeOption : undefined]}>
            <Text
              adjustsFontSizeToFit
              minimumFontScale={0.72}
              numberOfLines={1}
              style={[styles.label, isActive ? styles.activeLabel : undefined]}>
              {option.label}
            </Text>
          </Pressable>
        );
      })}
    </View>
  );
}

const styles = StyleSheet.create({
  shell: {
    flexDirection: 'row',
    backgroundColor: colors.surfaceMuted,
    borderRadius: radii.md,
    padding: 4,
    gap: 6,
    borderWidth: 1,
    borderColor: colors.divider,
  },
  option: {
    flex: 1,
    borderRadius: radii.md,
    paddingVertical: 11,
    paddingHorizontal: 12,
    alignItems: 'center',
  },
  activeOption: {
    backgroundColor: colors.surface,
  },
  label: {
    ...typography.micro,
    color: colors.textMuted,
    textAlign: 'center',
  },
  activeLabel: {
    color: colors.primaryStrong,
    fontWeight: '800',
  },
});

export default SegmentedControl;
