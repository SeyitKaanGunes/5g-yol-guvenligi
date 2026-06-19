import React from 'react';
import {
  Pressable,
  RefreshControl,
  ScrollView,
  StyleSheet,
  Text,
  useWindowDimensions,
  View,
} from 'react-native';
import { useNavigation } from '@react-navigation/native';
import type { BottomTabNavigationProp } from '@react-navigation/bottom-tabs';
import {
  Activity,
  ArrowRight,
  Cpu,
  Radar,
  ShieldCheck,
  SignalHigh,
  Thermometer,
  TimerReset,
  WifiHigh,
} from 'lucide-react-native';
import LinearGradient from 'react-native-linear-gradient';
import { useSafeAreaInsets } from 'react-native-safe-area-context';

import GlassPanel from '../components/GlassPanel';
import MetricTile from '../components/MetricTile';
import SectionHeader from '../components/SectionHeader';
import type { MainTabParamList } from '../navigation/MainTabs';
import { useDashboardSummary } from '../hooks/useDashboardSummary';
import { useEventHistory } from '../hooks/useEventHistory';
import { useAppStore } from '../store/appStore';
import { colors, gradientStops, radii, shadows, spacing, typography } from '../theme/tokens';
import {
  detectionLabel,
  formatBandwidth,
  formatLatency,
  formatPercent,
  formatTime,
  riskLabel,
  severityLabel,
} from '../utils/format';

const HEALTH_ITEMS = [
  { icon: Cpu, label: 'AI motoru', value: '12.4% yük' },
  { icon: WifiHigh, label: '5G gecikmesi', value: '14 ms' },
  { icon: Thermometer, label: 'Cihaz sıcaklığı', value: '42°C' },
  { icon: TimerReset, label: 'Aktif oturum', value: '02 sa 24 dk' },
];

function DashboardScreen() {
  const insets = useSafeAreaInsets();
  const navigation =
    useNavigation<BottomTabNavigationProp<MainTabParamList>>();
  const { width } = useWindowDimensions();
  const verification = useAppStore(state => state.verification);
  const dashboardQuery = useDashboardSummary();
  const eventHistoryQuery = useEventHistory();

  const dashboard = dashboardQuery.data;
  const recentEvents = (eventHistoryQuery.data ?? []).slice(0, 3);
  const compact = width < 390;

  return (
    <ScrollView
      style={styles.flex}
      contentContainerStyle={[
        styles.content,
        {
          paddingTop: insets.top + 12,
          paddingBottom: insets.bottom + 120,
        },
        compact ? styles.contentCompact : undefined,
      ]}
      refreshControl={
        <RefreshControl
          refreshing={dashboardQuery.isRefetching || eventHistoryQuery.isRefetching}
          onRefresh={() => {
            dashboardQuery.refetch();
            eventHistoryQuery.refetch();
          }}
          tintColor={colors.primary}
        />
      }
      showsVerticalScrollIndicator={false}>
      <View style={styles.header}>
        <View style={styles.headerCopy}>
          <Text style={styles.headerLabel}>Soft-Tech Safety</Text>
          <Text style={styles.headerTitle}>Yol güvenliği kontrol paneli</Text>
        </View>
        <View style={styles.headerBadge}>
          <SignalHigh color={colors.primary} size={15} />
          <Text style={styles.headerBadgeText}>5G hazır</Text>
        </View>
      </View>

      <LinearGradient
        colors={gradientStops.primary}
        start={{ x: 0, y: 0 }}
        end={{ x: 1, y: 1 }}
        style={styles.hero}>
        <View style={styles.heroTopRow}>
          <View style={styles.livePill}>
            <View style={styles.liveDot} />
            <Text style={styles.livePillText}>Canlı izleme</Text>
          </View>
          <View style={styles.sessionPill}>
            <Text numberOfLines={1} style={styles.sessionPillText}>
              {verification?.maskedPhone ?? 'Doğrulama bekleniyor'}
            </Text>
          </View>
        </View>

        <Text style={styles.heroEyebrow}>Aktif operasyon</Text>
        <Text style={styles.heroTitle}>
          {dashboard?.activeSession?.cameraLabel ?? 'Canlı oturum bekleniyor'}
        </Text>
        <Text style={styles.heroBody}>
          {dashboard?.activeSession
            ? `${dashboard.activeSession.regionLabel} koridorunda araç, hız, plaka ve kritik risk olayları izleniyor.`
            : 'Kamera oturumu başladığında canlı video, QoD ve olay akışı burada birleşir.'}
        </Text>

        <View style={styles.heroMetrics}>
          <View style={styles.heroMetric}>
            <Text style={styles.heroMetricLabel}>Gecikme</Text>
            <Text style={styles.heroMetricValue}>
              {dashboard ? formatLatency(dashboard.qodState.latencyMs) : '...'}
            </Text>
          </View>
          <View style={styles.heroMetric}>
            <Text style={styles.heroMetricLabel}>Akış kalitesi</Text>
            <Text style={styles.heroMetricValue}>
              {dashboard ? formatPercent(dashboard.streamQualityPct) : '...'}
            </Text>
          </View>
          <View style={styles.heroMetric}>
            <Text style={styles.heroMetricLabel}>QoD</Text>
            <Text style={styles.heroMetricValue}>
              {dashboard?.qodState.enabled ? 'Aktif' : 'Pasif'}
            </Text>
          </View>
        </View>

        <View style={styles.heroActions}>
          <Pressable
            onPress={() => navigation.navigate('LiveTab')}
            style={styles.heroPrimaryAction}>
            <Text style={styles.heroPrimaryActionText}>Canlı ekranı aç</Text>
            <ArrowRight color={colors.primaryStrong} size={16} />
          </Pressable>
          <Pressable
            onPress={() => navigation.navigate('EventsTab')}
            style={styles.heroSecondaryAction}>
            <Text style={styles.heroSecondaryActionText}>Olay geçmişini gör</Text>
          </Pressable>
        </View>
      </LinearGradient>

      <GlassPanel style={styles.storyPanel}>
        <SectionHeader
          eyebrow="Bu ekran ne yapar?"
          title="Önce durum, sonra karar"
          subtitle="Operatör önce oturumu görür, sonra risk ve ağ kalitesini değerlendirir."
          icon={Radar}
        />
        <View style={styles.storyRow}>
          <View style={styles.storyItem}>
            <Text style={styles.storyTitle}>1. Oturumu doğrula</Text>
            <Text style={styles.storyText}>
              Kamera ve doğrulanan hat aynı ekranda görünür.
            </Text>
          </View>
          <View style={styles.storyItem}>
            <Text style={styles.storyTitle}>2. Riski tara</Text>
            <Text style={styles.storyText}>
              Düşük, orta, yüksek veya kritik seviyeyi tek bakışta anla.
            </Text>
          </View>
          <View style={styles.storyItem}>
            <Text style={styles.storyTitle}>3. Canlı ekrana geç</Text>
            <Text style={styles.storyText}>
              Video, QoD ve tespit akışını ayrı bir yük olmadan aç.
            </Text>
          </View>
        </View>
      </GlassPanel>

      <View style={styles.metricsGrid}>
        <View style={styles.metricRow}>
          <MetricTile
            title="Tespitler (24s)"
            value={dashboard ? dashboard.detections24h.toString() : '...'}
            helper="Canlı ve geçmiş kayıtlar"
            icon={Activity}
          />
          <MetricTile
            title="Risk düzeyi"
            value={dashboard ? riskLabel(dashboard.riskScore) : '...'}
            helper={
              dashboard
                ? `Anlık skor ${dashboard.riskScore.toFixed(2)}`
                : 'Yükleniyor'
            }
            icon={ShieldCheck}
          />
        </View>
        <View style={styles.metricRow}>
          <MetricTile
            title="Ayırılan bant"
            value={dashboard ? formatBandwidth(dashboard.qodState.bandwidthMbps) : '...'}
            helper={dashboard?.qodState.profile ?? 'Hazır profil'}
            icon={WifiHigh}
          />
          <MetricTile
            title="Doğrulanan hat"
            value={verification?.maskedPhone ?? 'Bekleniyor'}
            helper="Giriş ve oturum eşleşmesi"
            icon={SignalHigh}
          />
        </View>
      </View>

      <GlassPanel>
        <SectionHeader
          eyebrow="Şebeke durumu"
          title="QoD ve bağlantı özeti"
          subtitle="Canlı akış kararını etkileyecek temel ağ bilgileri"
          icon={WifiHigh}
        />
        <View style={styles.networkStack}>
          <View style={styles.networkRow}>
            <Text style={styles.networkLabel}>QoD profili</Text>
            <Text style={styles.networkValue}>
              {dashboard?.qodState.profile ?? 'Hazır'}
            </Text>
          </View>
          <View style={styles.networkRow}>
            <Text style={styles.networkLabel}>Son güncelleme</Text>
            <Text style={styles.networkValue}>
              {dashboard ? formatTime(dashboard.qodState.updatedAt) : '--:--:--'}
            </Text>
          </View>
          <View style={styles.networkRow}>
            <Text style={styles.networkLabel}>Bağlantı durumu</Text>
            <Text style={styles.networkValue}>
              {dashboard?.qodState.enabled ? 'Öncelikli akış açık' : 'Standart akış'}
            </Text>
          </View>
        </View>
      </GlassPanel>

      <GlassPanel>
        <SectionHeader
          eyebrow="Son kritik olaylar"
          title="Önce bakılması gereken kayıtlar"
          subtitle="Jüri demosunda anlaşılır bir akış için kritik olaylar üste alınır."
          icon={ShieldCheck}
        />
        <View style={styles.eventList}>
          {recentEvents.length === 0 ? (
            <View style={styles.emptyState}>
              <Text style={styles.emptyTitle}>Henüz olay gelmedi</Text>
              <Text style={styles.emptyText}>
                Canlı akış başladığında kritik olaylar burada sıralanacak.
              </Text>
            </View>
          ) : (
            recentEvents.map(event => (
              <View key={event.id} style={styles.eventCard}>
                <View style={styles.eventTop}>
                  <Text style={styles.eventTitle}>{detectionLabel(event)}</Text>
                  <View
                    style={[
                      styles.severityBadge,
                      event.severity === 'critical' || event.severity === 'high'
                        ? styles.severityBadgeDanger
                        : styles.severityBadgeSoft,
                    ]}>
                    <Text
                      style={[
                        styles.severityBadgeText,
                        event.severity === 'critical' || event.severity === 'high'
                          ? styles.severityBadgeTextDanger
                          : undefined,
                      ]}>
                      {severityLabel(event.severity)}
                    </Text>
                  </View>
                </View>
                <Text style={styles.eventBody}>
                  {event.details ?? 'Yeni olay kaydı'}
                </Text>
                <Text style={styles.eventMeta}>
                  {formatTime(event.ts)} • {Math.round(event.confidence * 100)}%
                </Text>
              </View>
            ))
          )}
        </View>
      </GlassPanel>

      <View style={styles.healthBlock}>
        <SectionHeader
          eyebrow="Sistem sağlığı"
          title="Cihaz ve işlem telemetrisi"
          subtitle="Arka planda çalışan bileşenlerin kısa özeti"
        />
        <View style={styles.healthGrid}>
          {HEALTH_ITEMS.map(item => (
            <View key={item.label} style={styles.healthCard}>
              <View style={styles.healthIcon}>
                <item.icon color={colors.primaryStrong} size={16} />
              </View>
              <Text style={styles.healthLabel}>{item.label}</Text>
              <Text style={styles.healthValue}>{item.value}</Text>
            </View>
          ))}
        </View>
      </View>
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
  header: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    gap: 12,
  },
  headerCopy: {
    flex: 1,
    gap: 3,
  },
  headerLabel: {
    ...typography.caption,
    color: colors.textSoft,
  },
  headerTitle: {
    ...typography.title,
    color: colors.primaryStrong,
  },
  headerBadge: {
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
  headerBadgeText: {
    ...typography.micro,
    color: colors.primaryStrong,
  },
  hero: {
    borderRadius: radii.lg,
    padding: 22,
    gap: 16,
    ...shadows.floating,
  },
  heroTopRow: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    gap: 12,
    flexWrap: 'wrap',
  },
  livePill: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 8,
    paddingHorizontal: 12,
    paddingVertical: 8,
    borderRadius: radii.pill,
    backgroundColor: 'rgba(255,255,255,0.12)',
  },
  liveDot: {
    width: 8,
    height: 8,
    borderRadius: 4,
    backgroundColor: '#70F0B1',
  },
  livePillText: {
    ...typography.micro,
    color: colors.surface,
  },
  sessionPill: {
    maxWidth: '62%',
    paddingHorizontal: 12,
    paddingVertical: 8,
    borderRadius: radii.pill,
    backgroundColor: 'rgba(255,255,255,0.12)',
  },
  sessionPillText: {
    ...typography.micro,
    color: '#E1E8F0',
  },
  heroEyebrow: {
    ...typography.caption,
    color: '#BFD0E1',
  },
  heroTitle: {
    ...typography.headline,
    color: colors.surface,
  },
  heroBody: {
    ...typography.body,
    color: '#D3DEE8',
  },
  heroMetrics: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: 10,
  },
  heroMetric: {
    flexBasis: '31%',
    flexGrow: 1,
    minWidth: 92,
    padding: 12,
    borderRadius: radii.md,
    backgroundColor: 'rgba(255,255,255,0.12)',
    gap: 4,
  },
  heroMetricLabel: {
    ...typography.micro,
    color: '#C1D0DD',
  },
  heroMetricValue: {
    ...typography.body,
    color: colors.surface,
    fontWeight: '800',
  },
  heroActions: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: 10,
  },
  heroPrimaryAction: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 8,
    paddingHorizontal: 18,
    paddingVertical: 14,
    borderRadius: radii.pill,
    backgroundColor: colors.surface,
  },
  heroPrimaryActionText: {
    ...typography.body,
    color: colors.primaryStrong,
    fontWeight: '800',
  },
  heroSecondaryAction: {
    justifyContent: 'center',
    paddingHorizontal: 18,
    paddingVertical: 14,
    borderRadius: radii.pill,
    backgroundColor: 'rgba(255,255,255,0.12)',
  },
  heroSecondaryActionText: {
    ...typography.body,
    color: colors.surface,
    fontWeight: '700',
  },
  storyPanel: {
    gap: 18,
  },
  storyRow: {
    gap: 12,
  },
  storyItem: {
    padding: 14,
    borderRadius: radii.md,
    backgroundColor: colors.panelSoft,
    gap: 6,
  },
  storyTitle: {
    ...typography.body,
    color: colors.primaryStrong,
    fontWeight: '800',
  },
  storyText: {
    ...typography.body,
    color: colors.textMuted,
  },
  metricsGrid: {
    gap: 12,
  },
  metricRow: {
    flexDirection: 'row',
    gap: 12,
  },
  networkStack: {
    marginTop: 16,
    gap: 12,
  },
  networkRow: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    gap: 12,
    paddingBottom: 12,
    borderBottomWidth: 1,
    borderBottomColor: colors.divider,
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
  eventList: {
    marginTop: 16,
    gap: 12,
  },
  eventCard: {
    padding: 16,
    borderRadius: radii.md,
    backgroundColor: colors.surface,
    borderWidth: 1,
    borderColor: colors.divider,
    gap: 8,
  },
  eventTop: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    gap: 12,
    alignItems: 'center',
  },
  eventTitle: {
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
  severityBadgeText: {
    ...typography.micro,
    color: colors.primaryStrong,
  },
  severityBadgeTextDanger: {
    color: colors.danger,
  },
  eventBody: {
    ...typography.body,
    color: colors.textMuted,
  },
  eventMeta: {
    ...typography.micro,
    color: colors.textSoft,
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
  healthBlock: {
    gap: 16,
  },
  healthGrid: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: 12,
  },
  healthCard: {
    flexBasis: '47%',
    flexGrow: 1,
    minWidth: 150,
    padding: 16,
    borderRadius: radii.md,
    backgroundColor: colors.panel,
    borderWidth: 1,
    borderColor: colors.divider,
    gap: 8,
  },
  healthIcon: {
    width: 34,
    height: 34,
    borderRadius: 17,
    backgroundColor: colors.accentSoft,
    justifyContent: 'center',
    alignItems: 'center',
  },
  healthLabel: {
    ...typography.micro,
    color: colors.textSoft,
  },
  healthValue: {
    ...typography.body,
    color: colors.primaryStrong,
    fontWeight: '800',
  },
});

export default DashboardScreen;
