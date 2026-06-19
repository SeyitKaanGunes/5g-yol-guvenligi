import React, { useMemo, useState } from 'react';
import { ScrollView, StyleSheet, Text, useWindowDimensions, View } from 'react-native';
import { ListFilter, ShieldAlert } from 'lucide-react-native';
import { useSafeAreaInsets } from 'react-native-safe-area-context';

import GlassPanel from '../components/GlassPanel';
import SectionHeader from '../components/SectionHeader';
import SegmentedControl from '../components/SegmentedControl';
import { useEventHistory } from '../hooks/useEventHistory';
import { useAppStore } from '../store/appStore';
import { colors, radii, spacing, typography } from '../theme/tokens';
import {
  detectionLabel,
  formatDateLabel,
  formatTime,
  riskLabel,
  severityLabel,
} from '../utils/format';

type EventView = 'alerts' | 'results';

function EventsScreen() {
  const insets = useSafeAreaInsets();
  const { width } = useWindowDimensions();
  const [eventView, setEventView] = useState<EventView>('alerts');
  const liveEvents = useAppStore(state => state.liveEvents);
  const historyQuery = useEventHistory();

  const mergedEvents = useMemo(() => {
    const eventMap = new Map<string, (typeof liveEvents)[number]>();
    [...liveEvents, ...(historyQuery.data ?? [])].forEach(event => {
      eventMap.set(event.id, event);
    });

    return [...eventMap.values()].sort((a, b) => (a.ts < b.ts ? 1 : -1));
  }, [historyQuery.data, liveEvents]);

  const criticalCount = useMemo(
    () =>
      mergedEvents.filter(
        event => event.severity === 'high' || event.severity === 'critical',
      ).length,
    [mergedEvents],
  );

  const filteredEvents = useMemo(() => {
    if (eventView === 'results') {
      return mergedEvents;
    }

    return mergedEvents.filter(
      event =>
        event.severity === 'high' ||
        event.severity === 'critical' ||
        event.type === 'hazard' ||
        event.type === 'lane_drift',
    );
  }, [eventView, mergedEvents]);

  const latestTs = mergedEvents[0]?.ts;

  return (
    <ScrollView
      style={styles.flex}
      contentContainerStyle={[
        styles.content,
        {
          paddingTop: insets.top + 12,
          paddingBottom: insets.bottom + 120,
        },
        width < 390 ? styles.contentCompact : undefined,
      ]}
      showsVerticalScrollIndicator={false}>
      <SectionHeader
        eyebrow="Olay merkezi"
        title="Geçmiş ve canlı kayıtlar"
        subtitle="Operatörün en son ne olduğunu hızla anlayabilmesi için kayıtlar tek yerde toplanır."
        icon={ShieldAlert}
      />

      <GlassPanel>
        <SegmentedControl
          value={eventView}
          onChange={setEventView}
          options={[
            { label: 'Uyarılar', value: 'alerts' },
            { label: 'Tüm kayıtlar', value: 'results' },
          ]}
        />

        <View style={styles.summaryGrid}>
          <View style={styles.summaryCard}>
            <Text style={styles.summaryLabel}>Toplam kayıt</Text>
            <Text style={styles.summaryValue}>{mergedEvents.length}</Text>
            <Text style={styles.summaryHelper}>Canlı + geçmiş olaylar</Text>
          </View>
          <View style={styles.summaryCard}>
            <Text style={styles.summaryLabel}>Kritik uyarı</Text>
            <Text style={styles.summaryValue}>{criticalCount}</Text>
            <Text style={styles.summaryHelper}>Önce incelenmesi gerekenler</Text>
          </View>
          <View style={styles.summaryCard}>
            <Text style={styles.summaryLabel}>Aktif görünüm</Text>
            <Text style={styles.summaryValue}>
              {eventView === 'alerts' ? 'Uyarılar' : 'Tüm kayıtlar'}
            </Text>
            <Text style={styles.summaryHelper}>
              {eventView === 'alerts'
                ? 'Yüksek öncelik filtreli'
                : 'Tam denetim listesi'}
            </Text>
          </View>
          <View style={styles.summaryCard}>
            <Text style={styles.summaryLabel}>Son kayıt</Text>
            <Text style={styles.summaryValue}>
              {latestTs ? formatTime(latestTs) : '--:--:--'}
            </Text>
            <Text style={styles.summaryHelper}>Akış tazeliği</Text>
          </View>
        </View>
      </GlassPanel>

      <GlassPanel>
        <SectionHeader
          eyebrow="Filtrelenmiş akış"
          title="Zaman sıralı olay listesi"
          subtitle="Her kartta olay tipi, ciddiyet, açıklama ve kanıt niteliğindeki ek bilgiler görünür."
          icon={ListFilter}
        />

        <View style={styles.feed}>
          {filteredEvents.length === 0 ? (
            <View style={styles.emptyState}>
              <Text style={styles.emptyTitle}>Gösterilecek kayıt yok</Text>
              <Text style={styles.emptyText}>
                Canlı akış açıldığında veya filtre değiştiğinde sonuçlar burada
                görünecek.
              </Text>
            </View>
          ) : (
            filteredEvents.map(event => (
              <View key={event.id} style={styles.eventCard}>
                <View style={styles.eventHeader}>
                  <View style={styles.eventHeaderCopy}>
                    <Text style={styles.eventTitle}>{detectionLabel(event)}</Text>
                    <Text style={styles.eventTime}>{formatDateLabel(event.ts)}</Text>
                  </View>
                  <View
                    style={[
                      styles.severityBadge,
                      event.severity === 'high' || event.severity === 'critical'
                        ? styles.severityBadgeDanger
                        : styles.severityBadgeSoft,
                    ]}>
                    <Text
                      style={[
                        styles.severityText,
                        event.severity === 'high' || event.severity === 'critical'
                          ? styles.severityTextDanger
                          : undefined,
                      ]}>
                      {severityLabel(event.severity)}
                    </Text>
                  </View>
                </View>

                <Text style={styles.eventBody}>
                  {event.details ?? 'Yeni olay girdisi'}
                </Text>

                <View style={styles.metaRow}>
                  <Text style={styles.metaChip}>
                    Güven {Math.round(event.confidence * 100)}%
                  </Text>
                  {event.speedKmh ? (
                    <Text style={styles.metaChip}>{event.speedKmh} km/h</Text>
                  ) : null}
                  {event.plateText ? (
                    <Text style={styles.metaChip}>{event.plateText}</Text>
                  ) : null}
                  {typeof event.riskScore === 'number' ? (
                    <Text style={styles.metaChip}>
                      Risk {riskLabel(event.riskScore)}
                    </Text>
                  ) : null}
                </View>
              </View>
            ))
          )}
        </View>
      </GlassPanel>
    </ScrollView>
  );
}

const styles = StyleSheet.create({
  flex: {
    flex: 1,
    backgroundColor: colors.background,
  },
  content: {
    gap: spacing.lg,
    paddingHorizontal: 20,
  },
  contentCompact: {
    paddingHorizontal: 16,
  },
  summaryGrid: {
    marginTop: 18,
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: 12,
  },
  summaryCard: {
    flexBasis: '47%',
    flexGrow: 1,
    minWidth: 146,
    padding: 16,
    borderRadius: radii.md,
    backgroundColor: colors.surface,
    borderWidth: 1,
    borderColor: colors.divider,
    gap: 4,
  },
  summaryLabel: {
    ...typography.caption,
    color: colors.textSoft,
  },
  summaryValue: {
    ...typography.title,
    color: colors.primaryStrong,
  },
  summaryHelper: {
    ...typography.micro,
    color: colors.textMuted,
  },
  feed: {
    marginTop: 18,
    gap: spacing.md,
  },
  eventCard: {
    padding: 16,
    borderRadius: radii.md,
    backgroundColor: colors.surface,
    borderWidth: 1,
    borderColor: colors.divider,
    gap: 10,
  },
  eventHeader: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    gap: 12,
    alignItems: 'flex-start',
  },
  eventHeaderCopy: {
    flex: 1,
    gap: 4,
  },
  eventTitle: {
    ...typography.body,
    color: colors.primaryStrong,
    fontWeight: '800',
  },
  eventTime: {
    ...typography.micro,
    color: colors.textSoft,
  },
  severityBadge: {
    paddingHorizontal: 10,
    paddingVertical: 6,
    borderRadius: radii.pill,
  },
  severityBadgeSoft: {
    backgroundColor: colors.accentSoft,
  },
  severityBadgeDanger: {
    backgroundColor: colors.dangerSoft,
  },
  severityText: {
    ...typography.micro,
    color: colors.primaryStrong,
  },
  severityTextDanger: {
    color: colors.danger,
  },
  eventBody: {
    ...typography.body,
    color: colors.textMuted,
  },
  metaRow: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: 8,
  },
  metaChip: {
    ...typography.micro,
    color: colors.primaryStrong,
    paddingHorizontal: 10,
    paddingVertical: 6,
    borderRadius: radii.pill,
    backgroundColor: colors.surfaceMuted,
  },
  emptyState: {
    padding: 16,
    borderRadius: radii.md,
    backgroundColor: colors.panelSoft,
    gap: 6,
  },
  emptyTitle: {
    ...typography.body,
    color: colors.primaryStrong,
    fontWeight: '800',
  },
  emptyText: {
    ...typography.body,
    color: colors.textMuted,
  },
});

export default EventsScreen;
