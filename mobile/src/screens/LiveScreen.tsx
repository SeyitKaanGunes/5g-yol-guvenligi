import React, { useEffect, useMemo, useState } from 'react';
import {
  ActivityIndicator,
  Pressable,
  ScrollView,
  StyleSheet,
  Text,
  useWindowDimensions,
  View,
} from 'react-native';
import Video from 'react-native-video';
import { useIsFocused } from '@react-navigation/native';
import {
  ChartSpline,
  Gauge,
  ShieldAlert,
  VideoIcon,
  WifiHigh,
} from 'lucide-react-native';
import { useSafeAreaInsets } from 'react-native-safe-area-context';

import DetectionOverlay from '../components/DetectionOverlay';
import GlassPanel from '../components/GlassPanel';
import SectionHeader from '../components/SectionHeader';
import SegmentedControl from '../components/SegmentedControl';
import { useDashboardSummary } from '../hooks/useDashboardSummary';
import { useLiveSession } from '../hooks/useLiveSession';
import { useQodToggle } from '../hooks/useQodToggle';
import { colors, radii, shadows, spacing, typography } from '../theme/tokens';
import {
  detectionLabel,
  formatBandwidth,
  formatDateLabel,
  formatLatency,
  formatPercent,
  formatTime,
  riskLabel,
  severityLabel,
  vehicleTypeLabel,
} from '../utils/format';

type LivePanel = 'detections' | 'network' | 'vehicle';

function LiveScreen() {
  const insets = useSafeAreaInsets();
  const { width } = useWindowDimensions();
  const isFocused = useIsFocused();
  const [activePanel, setActivePanel] = useState<LivePanel>('detections');
  const [videoState, setVideoState] = useState<'loading' | 'ready' | 'error'>(
    'loading',
  );
  const dashboardQuery = useDashboardSummary();
  const liveSessionQuery = useLiveSession(isFocused);
  const qodMutation = useQodToggle(
    liveSessionQuery.data?.id,
    dashboardQuery.data?.qodState,
  );

  const liveEvents = liveSessionQuery.liveEvents;
  const overlayEvents = useMemo(
    () => liveEvents.filter(event => event.bbox).slice(0, 2),
    [liveEvents],
  );
  const latestEvent = liveEvents[0];
  const latestVehicle = liveEvents.find(event => event.type === 'vehicle' || event.vehicleType || event.vehicleClass);
  const latestSpeed = liveEvents.find(event => typeof event.speedKmh === 'number');
  const latestPlate = liveEvents.find(event => event.plateText);
  const qodState = dashboardQuery.data?.qodState;

  useEffect(() => {
    if (liveSessionQuery.data?.streamUrl) {
      setVideoState('loading');
    }
  }, [liveSessionQuery.data?.streamUrl]);

  const renderPanel = () => {
    if (activePanel === 'detections') {
      return (
        <GlassPanel>
          <SectionHeader
            eyebrow="Canlı tespit akışı"
            title="Olayları önem sırasıyla izle"
            subtitle="Yalnızca backend event kanalından gelen doğrulanmış akış gösterilir."
            icon={ShieldAlert}
          />
          <View style={styles.listWrap}>
            {liveEvents.length === 0 ? (
              <View style={styles.emptyState}>
                <Text style={styles.emptyTitle}>Henüz canlı kayıt gelmedi</Text>
                <Text style={styles.emptyText}>
                  Video hazır olduğunda plaka, hız ve risk olayları burada
                  akmaya başlar.
                </Text>
              </View>
            ) : (
              liveEvents.slice(0, 5).map(event => (
                <View key={event.id} style={styles.feedCard}>
                  <View style={styles.feedCardTop}>
                    <Text style={styles.feedTitle}>{detectionLabel(event)}</Text>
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
                  <Text style={styles.feedBody}>
                    {event.details ?? 'Yeni canlı olay'}
                  </Text>
                  <Text style={styles.feedMeta}>
                    {formatDateLabel(event.ts)} • {Math.round(event.confidence * 100)}
                    %
                  </Text>
                </View>
              ))
            )}
          </View>
        </GlassPanel>
      );
    }

    if (activePanel === 'network') {
      return (
        <GlassPanel>
          <SectionHeader
            eyebrow="Ağ ve QoD"
            title="Canlı bağlantı görünümü"
            subtitle="QoD değiştiğinde canlı ekran ve dashboard aynı durumu gösterir."
            icon={WifiHigh}
          />
          <View style={styles.networkPanel}>
            <View style={styles.networkRow}>
              <Text style={styles.networkLabel}>Şebeke profili</Text>
              <Text style={styles.networkValue}>{qodState?.profile ?? 'Hazır'}</Text>
            </View>
            <View style={styles.networkRow}>
              <Text style={styles.networkLabel}>Gecikme</Text>
              <Text style={styles.networkValue}>
                {qodState ? formatLatency(qodState.latencyMs) : '...'}
              </Text>
            </View>
            <View style={styles.networkRow}>
              <Text style={styles.networkLabel}>Ayrılan bant</Text>
              <Text style={styles.networkValue}>
                {qodState ? formatBandwidth(qodState.bandwidthMbps) : '...'}
              </Text>
            </View>
            <View style={styles.networkRow}>
              <Text style={styles.networkLabel}>Öncelik durumu</Text>
              <Text style={styles.networkValue}>
                {qodState?.enabled ? 'QoD açık' : 'Standart akış'}
              </Text>
            </View>
            <View style={styles.networkRowNoDivider}>
              <Text style={styles.networkLabel}>Son güncelleme</Text>
              <Text style={styles.networkValue}>
                {qodState ? formatTime(qodState.updatedAt) : '--:--:--'}
              </Text>
            </View>
          </View>
          {qodMutation.isError ? (
            <Text style={styles.failureText}>
              QoD geçişi tamamlanamadı. Son güvenli ağ durumu korunuyor.
            </Text>
          ) : null}
        </GlassPanel>
      );
    }

    return (
      <GlassPanel>
        <SectionHeader
          eyebrow="Araç özeti"
          title="Araç odaklı metrikler"
          subtitle="Hız, plaka ve risk bilgisi tek blokta toplanır."
          icon={ChartSpline}
        />
        <View style={styles.vehicleGrid}>
          <View style={styles.vehicleCard}>
            <Text style={styles.vehicleLabel}>Tür</Text>
            <Text style={styles.vehicleValue}>
              {latestVehicle ? vehicleTypeLabel(latestVehicle) : 'Bekleniyor'}
            </Text>
          </View>
          <View style={styles.vehicleCard}>
            <Text style={styles.vehicleLabel}>Hız</Text>
            <Text style={styles.vehicleValue}>
              {typeof latestSpeed?.speedKmh === 'number'
                ? `${latestSpeed.speedKmh} km/h`
                : 'Bekleniyor'}
            </Text>
          </View>
          <View style={styles.vehicleCard}>
            <Text style={styles.vehicleLabel}>Plaka</Text>
            <Text style={styles.vehicleValue}>
              {latestPlate?.plateText ?? 'Henüz okunmadı'}
            </Text>
          </View>
          <View style={styles.vehicleCard}>
            <Text style={styles.vehicleLabel}>Risk düzeyi</Text>
            <Text style={styles.vehicleValue}>
              {typeof latestEvent?.riskScore === 'number'
                ? riskLabel(latestEvent.riskScore)
                : dashboardQuery.data
                  ? riskLabel(dashboardQuery.data.riskScore)
                  : 'Düşük'}
            </Text>
          </View>
          <View style={styles.vehicleCard}>
            <Text style={styles.vehicleLabel}>Koridor</Text>
            <Text numberOfLines={2} style={styles.vehicleValue}>
              {liveSessionQuery.data?.regionLabel ?? 'Canlı koridor bekleniyor'}
            </Text>
          </View>
        </View>
      </GlassPanel>
    );
  };

  return (
    <View style={styles.flex}>
      <ScrollView
        contentContainerStyle={[
          styles.content,
          {
            paddingTop: insets.top + 12,
            paddingBottom: insets.bottom + 120,
          },
          width < 390 ? styles.contentCompact : undefined,
        ]}
        showsVerticalScrollIndicator={false}>
        <View style={styles.header}>
          <View>
            <Text style={styles.headerLabel}>Canlı analiz</Text>
            <Text style={styles.headerTitle}>
              {liveSessionQuery.data?.regionLabel ?? 'Canlı koridor'}
            </Text>
          </View>
          <View style={styles.headerStatus}>
            <View style={styles.headerPulse} />
            <Text style={styles.headerStatusText}>AI çevrimiçi</Text>
          </View>
        </View>

        <View style={styles.videoFrame}>
          {liveSessionQuery.isLoading && !liveSessionQuery.data ? (
            <View style={styles.centerState}>
              <ActivityIndicator color={colors.surface} />
              <Text style={styles.centerStateText}>Canlı oturum hazırlanıyor</Text>
            </View>
          ) : liveSessionQuery.data ? (
            <>
              <Video
                controls={false}
                muted
                onError={() => setVideoState('error')}
                onLoad={() => setVideoState('ready')}
                onLoadStart={() => setVideoState('loading')}
                paused={!isFocused}
                repeat
                resizeMode="cover"
                source={{ uri: liveSessionQuery.data.streamUrl }}
                style={StyleSheet.absoluteFill}
              />
              <View style={styles.videoTint} />
              {videoState !== 'ready' ? (
                <View style={styles.videoState}>
                  {videoState === 'error' ? (
                    <>
                      <Text style={styles.videoStateTitle}>
                        Akış şu an görüntülenemiyor
                      </Text>
                      <Text style={styles.videoStateBody}>
                        Mock video yanıt vermedi. Olay verisi arka planda akmaya
                        devam ediyor.
                      </Text>
                    </>
                  ) : (
                    <>
                      <ActivityIndicator color={colors.surface} />
                      <Text style={styles.videoStateTitle}>
                        Canlı video yükleniyor
                      </Text>
                    </>
                  )}
                </View>
              ) : null}

              <DetectionOverlay events={overlayEvents} />

              <View style={styles.videoTopBadges}>
                <View style={styles.analysisBadge}>
                  <Text style={styles.analysisBadgeText}>CANLI ANALİZ</Text>
                </View>
                <View style={styles.cameraBadge}>
                  <VideoIcon color={colors.surface} size={14} />
                  <Text numberOfLines={1} style={styles.cameraBadgeText}>
                    {liveSessionQuery.data.cameraLabel}
                  </Text>
                </View>
              </View>

              <View style={styles.qodPanel}>
                <View>
                  <Text style={styles.qodLabel}>Network Priority</Text>
                  <Text style={styles.qodValue}>
                    {qodState?.enabled ? 'QoD aktif' : 'QoD pasif'}
                  </Text>
                </View>
                <Pressable
                  onPress={() => qodMutation.mutate(!(qodState?.enabled ?? false))}
                  style={[
                    styles.toggle,
                    qodState?.enabled ? styles.toggleActive : undefined,
                  ]}>
                  <View
                    style={[
                      styles.toggleKnob,
                      qodState?.enabled ? styles.toggleKnobActive : undefined,
                    ]}
                  />
                </Pressable>
              </View>
            </>
          ) : (
            <View style={styles.centerState}>
              <Text style={styles.centerStateText}>Aktif canlı oturum bulunamadı</Text>
            </View>
          )}
        </View>

        <View style={styles.quickStats}>
          <View style={styles.quickStat}>
            <Text style={styles.quickStatLabel}>Risk</Text>
            <Text style={styles.quickStatValue}>
              {typeof latestEvent?.riskScore === 'number'
                ? riskLabel(latestEvent.riskScore)
                : dashboardQuery.data
                  ? riskLabel(dashboardQuery.data.riskScore)
                  : 'Düşük'}
            </Text>
          </View>
          <View style={styles.quickStat}>
            <Text style={styles.quickStatLabel}>Hız</Text>
            <Text style={styles.quickStatValue}>
              {typeof latestSpeed?.speedKmh === 'number'
                ? `${latestSpeed.speedKmh} km/h`
                : '--'}
            </Text>
          </View>
          <View style={styles.quickStat}>
            <Text style={styles.quickStatLabel}>Plaka</Text>
            <Text numberOfLines={1} style={styles.quickStatValue}>
              {latestPlate?.plateText ?? '--'}
            </Text>
          </View>
        </View>

        <SegmentedControl
          value={activePanel}
          onChange={setActivePanel}
          options={[
            { label: 'Tespitler', value: 'detections' },
            { label: 'Ağ', value: 'network' },
            { label: 'Araç', value: 'vehicle' },
          ]}
        />

        {renderPanel()}

        <GlassPanel>
          <SectionHeader
            eyebrow="İşlem özeti"
            title="Canlı işleme sağlığı"
            subtitle="Video ve AI hattının operatöre yansıyan performans özeti"
            icon={Gauge}
          />
          <View style={styles.processingStrip}>
            <View style={styles.processingItem}>
              <Text style={styles.processingLabel}>Akış kalitesi</Text>
              <Text style={styles.processingValue}>
                {dashboardQuery.data
                  ? formatPercent(dashboardQuery.data.streamQualityPct)
                  : '...'}
              </Text>
            </View>
            <View style={styles.processingItem}>
              <Text style={styles.processingLabel}>Algılama güveni</Text>
              <Text style={styles.processingValue}>
                {latestEvent ? `${Math.round(latestEvent.confidence * 100)}%` : 'Bekleniyor'}
              </Text>
            </View>
            <View style={styles.processingItem}>
              <Text style={styles.processingLabel}>Son olay</Text>
              <Text style={styles.processingValue}>
                {latestEvent ? formatTime(latestEvent.ts) : '--:--:--'}
              </Text>
            </View>
          </View>
        </GlassPanel>
      </ScrollView>
    </View>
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
  header: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    gap: 12,
  },
  headerLabel: {
    ...typography.caption,
    color: colors.textSoft,
  },
  headerTitle: {
    ...typography.title,
    color: colors.primaryStrong,
    maxWidth: 240,
  },
  headerStatus: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 8,
    paddingHorizontal: 12,
    paddingVertical: 10,
    borderRadius: radii.pill,
    backgroundColor: colors.surface,
    borderWidth: 1,
    borderColor: colors.divider,
  },
  headerPulse: {
    width: 8,
    height: 8,
    borderRadius: 4,
    backgroundColor: colors.success,
  },
  headerStatusText: {
    ...typography.micro,
    color: colors.primaryStrong,
  },
  videoFrame: {
    aspectRatio: 1.1,
    borderRadius: radii.lg,
    overflow: 'hidden',
    backgroundColor: colors.liveSurface,
    ...shadows.floating,
  },
  centerState: {
    flex: 1,
    justifyContent: 'center',
    alignItems: 'center',
    gap: 10,
    paddingHorizontal: 28,
  },
  centerStateText: {
    ...typography.body,
    color: colors.surface,
    textAlign: 'center',
  },
  videoTint: {
    ...StyleSheet.absoluteFillObject,
    backgroundColor: 'rgba(8, 14, 22, 0.26)',
  },
  videoState: {
    position: 'absolute',
    top: '34%',
    left: 20,
    right: 20,
    padding: 18,
    borderRadius: radii.md,
    backgroundColor: colors.overlay,
    alignItems: 'center',
    gap: 8,
  },
  videoStateTitle: {
    ...typography.body,
    color: colors.surface,
    fontWeight: '800',
    textAlign: 'center',
  },
  videoStateBody: {
    ...typography.micro,
    color: '#D2DEE8',
    textAlign: 'center',
  },
  videoTopBadges: {
    position: 'absolute',
    top: 16,
    left: 16,
    right: 16,
    flexDirection: 'row',
    justifyContent: 'space-between',
    gap: 10,
  },
  analysisBadge: {
    paddingHorizontal: 12,
    paddingVertical: 8,
    borderRadius: radii.pill,
    backgroundColor: colors.danger,
  },
  analysisBadgeText: {
    ...typography.micro,
    color: colors.surface,
  },
  cameraBadge: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 8,
    maxWidth: '58%',
    paddingHorizontal: 12,
    paddingVertical: 8,
    borderRadius: radii.pill,
    backgroundColor: 'rgba(255,255,255,0.14)',
  },
  cameraBadgeText: {
    ...typography.micro,
    color: colors.surface,
    flexShrink: 1,
  },
  qodPanel: {
    position: 'absolute',
    left: 16,
    right: 16,
    bottom: 16,
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    paddingHorizontal: 14,
    paddingVertical: 12,
    borderRadius: radii.md,
    backgroundColor: 'rgba(255,255,255,0.14)',
  },
  qodLabel: {
    ...typography.micro,
    color: '#D0DCE6',
  },
  qodValue: {
    ...typography.body,
    color: colors.surface,
    fontWeight: '800',
  },
  toggle: {
    width: 54,
    height: 32,
    borderRadius: 16,
    padding: 4,
    justifyContent: 'center',
    backgroundColor: 'rgba(255,255,255,0.24)',
  },
  toggleActive: {
    backgroundColor: colors.accent,
  },
  toggleKnob: {
    width: 24,
    height: 24,
    borderRadius: 12,
    backgroundColor: colors.surface,
  },
  toggleKnobActive: {
    alignSelf: 'flex-end',
  },
  quickStats: {
    flexDirection: 'row',
    gap: 10,
  },
  quickStat: {
    flex: 1,
    padding: 14,
    borderRadius: radii.md,
    backgroundColor: colors.panel,
    borderWidth: 1,
    borderColor: colors.divider,
  },
  quickStatLabel: {
    ...typography.caption,
    color: colors.textSoft,
  },
  quickStatValue: {
    ...typography.body,
    color: colors.primaryStrong,
    fontWeight: '800',
    marginTop: 4,
  },
  listWrap: {
    marginTop: 16,
    gap: 12,
  },
  emptyState: {
    padding: 16,
    borderRadius: radii.md,
    backgroundColor: colors.panelSoft,
    gap: 4,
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
  feedCard: {
    padding: 16,
    borderRadius: radii.md,
    backgroundColor: colors.surface,
    borderWidth: 1,
    borderColor: colors.divider,
    gap: 8,
  },
  feedCardTop: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    gap: 10,
    alignItems: 'center',
  },
  feedTitle: {
    ...typography.body,
    color: colors.primaryStrong,
    fontWeight: '800',
    flex: 1,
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
  feedBody: {
    ...typography.body,
    color: colors.textMuted,
  },
  feedMeta: {
    ...typography.micro,
    color: colors.textSoft,
  },
  networkPanel: {
    marginTop: 16,
  },
  networkRow: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    gap: 12,
    paddingBottom: 12,
    marginBottom: 12,
    borderBottomWidth: 1,
    borderBottomColor: colors.divider,
  },
  networkRowNoDivider: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    gap: 12,
  },
  networkLabel: {
    ...typography.body,
    color: colors.textMuted,
  },
  networkValue: {
    ...typography.body,
    color: colors.primaryStrong,
    fontWeight: '800',
    textAlign: 'right',
    flexShrink: 1,
  },
  failureText: {
    ...typography.micro,
    color: colors.danger,
    marginTop: 12,
  },
  vehicleGrid: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: 12,
    marginTop: 16,
  },
  vehicleCard: {
    flexBasis: '47%',
    flexGrow: 1,
    minWidth: 150,
    padding: 16,
    borderRadius: radii.md,
    backgroundColor: colors.surface,
    borderWidth: 1,
    borderColor: colors.divider,
    gap: 6,
  },
  vehicleLabel: {
    ...typography.caption,
    color: colors.textSoft,
  },
  vehicleValue: {
    ...typography.body,
    color: colors.primaryStrong,
    fontWeight: '800',
  },
  processingStrip: {
    marginTop: 16,
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: 12,
  },
  processingItem: {
    flexBasis: '31%',
    flexGrow: 1,
    minWidth: 92,
    padding: 14,
    borderRadius: radii.md,
    backgroundColor: colors.panelSoft,
    gap: 6,
  },
  processingLabel: {
    ...typography.micro,
    color: colors.textSoft,
  },
  processingValue: {
    ...typography.body,
    color: colors.primaryStrong,
    fontWeight: '800',
  },
});

export default LiveScreen;
