import React from 'react';
import { StyleSheet, Text, View } from 'react-native';

import type { DetectionEvent } from '../api/contracts';
import { colors, radii, typography } from '../theme/tokens';
import { detectionLabel } from '../utils/format';

interface DetectionOverlayProps {
  events: DetectionEvent[];
}

const severityColor = {
  low: '#8AB7FF',
  medium: '#F6B846',
  high: '#FF7B6B',
  critical: '#E14242',
};

function DetectionOverlay({ events }: DetectionOverlayProps) {
  return (
    <View pointerEvents="none" style={StyleSheet.absoluteFill}>
      {events
        .filter(event => event.bbox)
        .slice(0, 3)
        .map(event => {
          const bbox = event.bbox!;
          const placeInside = bbox.y < 0.12;

          return (
            <View
              key={event.id}
              style={[
                styles.box,
                {
                  left: `${bbox.x * 100}%`,
                  top: `${bbox.y * 100}%`,
                  width: `${bbox.width * 100}%`,
                  height: `${bbox.height * 100}%`,
                  borderColor: severityColor[event.severity],
                },
              ]}>
              <View
                style={[
                  styles.label,
                  placeInside ? styles.labelInside : styles.labelAbove,
                  { backgroundColor: severityColor[event.severity] },
                ]}>
                <Text
                  ellipsizeMode="tail"
                  numberOfLines={1}
                  style={styles.labelText}>
                  {detectionLabel(event)} · {Math.round(event.confidence * 100)}%
                </Text>
              </View>
            </View>
          );
        })}
    </View>
  );
}

const styles = StyleSheet.create({
  box: {
    position: 'absolute',
    borderWidth: 2,
    borderRadius: radii.sm,
    overflow: 'visible',
  },
  label: {
    position: 'absolute',
    left: 0,
    minWidth: 86,
    maxWidth: 132,
    paddingHorizontal: 10,
    paddingVertical: 5,
    borderRadius: radii.pill,
    alignSelf: 'flex-start',
  },
  labelAbove: {
    top: -28,
  },
  labelInside: {
    top: 8,
  },
  labelText: {
    ...typography.micro,
    color: colors.surface,
  },
});

export default DetectionOverlay;
