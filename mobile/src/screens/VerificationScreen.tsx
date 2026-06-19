import React, { useEffect } from 'react';
import {
  KeyboardAvoidingView,
  Platform,
  ScrollView,
  StyleSheet,
  Text,
  TextInput,
  View,
} from 'react-native';
import { Controller, useForm } from 'react-hook-form';
import {
  CheckCircle2,
  Phone,
  ShieldCheck,
  Sparkles,
  WifiHigh,
} from 'lucide-react-native';
import type { NativeStackScreenProps } from '@react-navigation/native-stack';
import { useSafeAreaInsets } from 'react-native-safe-area-context';

import GlassPanel from '../components/GlassPanel';
import PrimaryButton from '../components/PrimaryButton';
import type { RootStackParamList } from '../navigation/RootNavigator';
import { useVerification } from '../hooks/useVerification';
import { colors, radii, spacing, typography } from '../theme/tokens';

type Props = NativeStackScreenProps<RootStackParamList, 'Verification'>;

type PhoneForm = {
  phoneNumber: string;
};

function VerificationScreen({ navigation }: Props) {
  const insets = useSafeAreaInsets();
  const verificationMutation = useVerification();
  const { control, handleSubmit, formState } = useForm<PhoneForm>({
    defaultValues: {
      phoneNumber: '0532 555 45 67',
    },
  });

  useEffect(() => {
    if (!verificationMutation.isSuccess) {
      return;
    }

    const timer = setTimeout(() => {
      navigation.reset({
        index: 0,
        routes: [{ name: 'MainTabs' }],
      });
    }, 1800);

    return () => clearTimeout(timer);
  }, [navigation, verificationMutation.isSuccess]);

  const onSubmit = handleSubmit(async values => {
    await verificationMutation.mutateAsync(values.phoneNumber.replace(/\D/g, ''));
  });

  return (
    <KeyboardAvoidingView
      behavior={Platform.OS === 'ios' ? 'padding' : undefined}
      style={styles.flex}>
      <ScrollView
        contentContainerStyle={[
          styles.content,
          {
            paddingTop: insets.top + 20,
            paddingBottom: insets.bottom + 36,
          },
        ]}
        keyboardShouldPersistTaps="handled"
        showsVerticalScrollIndicator={false}>
        <View style={styles.hero}>
          <View style={styles.kicker}>
            <ShieldCheck color={colors.primary} size={14} />
            <Text style={styles.kickerText}>Güvenli Başlangıç</Text>
          </View>

          <View style={styles.heroIcon}>
            <ShieldCheck color={colors.primary} size={32} strokeWidth={2.2} />
          </View>

          <Text style={styles.title}>Numaranı sessizce doğrula</Text>
          <Text style={styles.subtitle}>
            SMS beklemeden, operatör doğrulamasıyla giriş yap. Doğrulama
            tamamlandığında canlı analiz ekranı doğrudan açılır.
          </Text>
        </View>

        <GlassPanel style={styles.panel}>
          <View style={styles.panelTop}>
            <View style={styles.panelBadge}>
              <Phone color={colors.primary} size={16} />
              <Text style={styles.panelBadgeText}>Number Verification</Text>
            </View>
            <Text style={styles.modeText}>SMS gönderilmez</Text>
          </View>

          <View style={styles.stepsRow}>
            <View style={styles.stepCard}>
              <Phone color={colors.primary} size={16} />
              <Text style={styles.stepTitle}>Numara</Text>
              <Text style={styles.stepText}>Hat bilgisi alınır</Text>
            </View>
            <View style={styles.stepCard}>
              <WifiHigh color={colors.primary} size={16} />
              <Text style={styles.stepTitle}>Şebeke</Text>
              <Text style={styles.stepText}>Sessiz doğrulama yapılır</Text>
            </View>
            <View style={styles.stepCard}>
              <Sparkles color={colors.primary} size={16} />
              <Text style={styles.stepTitle}>Oturum</Text>
              <Text style={styles.stepText}>Canlı izleme açılır</Text>
            </View>
          </View>

          <View style={styles.formGroup}>
            <Text style={styles.label}>Telefon numarası</Text>
            <View style={styles.inputShell}>
              <View style={styles.countryPrefix}>
                <Text style={styles.countryPrefixText}>+90</Text>
              </View>
              <Controller
                control={control}
                name="phoneNumber"
                rules={{
                  validate: value =>
                    value.replace(/\D/g, '').length >= 10 ||
                    'Geçerli bir telefon numarası girin.',
                }}
                render={({ field: { onChange, onBlur, value } }) => (
                  <TextInput
                    autoComplete="tel"
                    keyboardType="phone-pad"
                    onBlur={onBlur}
                    onChangeText={onChange}
                    placeholder="5xx xxx xx xx"
                    placeholderTextColor={colors.textSoft}
                    style={[
                      styles.input,
                      formState.errors.phoneNumber ? styles.inputError : undefined,
                    ]}
                    value={value}
                  />
                )}
              />
            </View>
            <Text style={styles.helper}>
              Yalnızca canlı demo oturumu başlatmak için kullanılır.
            </Text>
            {formState.errors.phoneNumber ? (
              <Text style={styles.errorText}>
                {formState.errors.phoneNumber.message}
              </Text>
            ) : null}
          </View>

          <View style={styles.hintWrap}>
            <Text style={styles.hintTitle}>Test senaryoları</Text>
            <Text style={styles.hintText}>
              `0000` eşleşme hatası, `8888` ağ hatası, `9999` zaman aşımı
              simüle eder.
            </Text>
          </View>

          <PrimaryButton
            label={
              verificationMutation.isPending
                ? 'Doğrulama sürüyor'
                : 'Sessiz doğrulamayı başlat'
            }
            loading={verificationMutation.isPending}
            onPress={onSubmit}
          />

          {verificationMutation.isSuccess ? (
            <View style={styles.successCard}>
              <CheckCircle2 color={colors.success} size={20} />
              <View style={styles.messageCopy}>
                <Text style={styles.successTitle}>Doğrulama tamamlandı</Text>
                <Text style={styles.successText}>
                  {verificationMutation.data.maskedPhone} için güvenli oturum
                  açılıyor.
                </Text>
              </View>
            </View>
          ) : null}

          {verificationMutation.isError ? (
            <View style={styles.failureCard}>
              <Text style={styles.failureTitle}>Doğrulama başarısız</Text>
              <Text style={styles.failureText}>
                {verificationMutation.error.message}
              </Text>
            </View>
          ) : null}
        </GlassPanel>

        <Text style={styles.footnote}>
          Doğrulama sonrası uygulama, 5G akış önceliği ve canlı olay ekranlarını
          otomatik yükler.
        </Text>
      </ScrollView>
    </KeyboardAvoidingView>
  );
}

const styles = StyleSheet.create({
  flex: {
    flex: 1,
    backgroundColor: colors.background,
  },
  content: {
    paddingHorizontal: 20,
    gap: spacing.xl,
  },
  hero: {
    alignItems: 'center',
    gap: spacing.md,
    paddingHorizontal: 12,
  },
  kicker: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 8,
    paddingHorizontal: 12,
    paddingVertical: 8,
    borderRadius: radii.pill,
    backgroundColor: colors.accentSoft,
  },
  kickerText: {
    ...typography.micro,
    color: colors.primaryStrong,
  },
  heroIcon: {
    width: 88,
    height: 88,
    borderRadius: 30,
    justifyContent: 'center',
    alignItems: 'center',
    backgroundColor: colors.surface,
    borderWidth: 1,
    borderColor: colors.border,
  },
  title: {
    ...typography.headline,
    color: colors.primaryStrong,
    textAlign: 'center',
  },
  subtitle: {
    ...typography.body,
    color: colors.textMuted,
    textAlign: 'center',
    maxWidth: 330,
  },
  panel: {
    gap: spacing.lg,
  },
  panelTop: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    flexWrap: 'wrap',
    gap: 12,
  },
  panelBadge: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 8,
    paddingHorizontal: 12,
    paddingVertical: 8,
    borderRadius: radii.pill,
    backgroundColor: colors.surfaceMuted,
  },
  panelBadgeText: {
    ...typography.micro,
    color: colors.primary,
  },
  modeText: {
    ...typography.micro,
    color: colors.textSoft,
  },
  stepsRow: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: 10,
  },
  stepCard: {
    flexBasis: '31%',
    flexGrow: 1,
    minWidth: 92,
    padding: 14,
    borderRadius: radii.md,
    backgroundColor: colors.panelSoft,
    gap: 8,
  },
  stepTitle: {
    ...typography.micro,
    color: colors.primaryStrong,
    fontWeight: '800',
  },
  stepText: {
    ...typography.micro,
    color: colors.textMuted,
    lineHeight: 16,
  },
  formGroup: {
    gap: 8,
  },
  label: {
    ...typography.caption,
    color: colors.textSoft,
  },
  inputShell: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 10,
    padding: 8,
    borderRadius: radii.md,
    borderWidth: 1,
    borderColor: colors.border,
    backgroundColor: colors.surface,
  },
  countryPrefix: {
    minWidth: 56,
    paddingHorizontal: 10,
    paddingVertical: 14,
    borderRadius: radii.sm,
    alignItems: 'center',
    backgroundColor: colors.surfaceMuted,
  },
  countryPrefixText: {
    ...typography.body,
    color: colors.primaryStrong,
    fontWeight: '700',
  },
  input: {
    flex: 1,
    minHeight: 48,
    color: colors.text,
    fontSize: 17,
    fontWeight: '700',
    paddingHorizontal: 4,
  },
  inputError: {
    color: colors.danger,
  },
  helper: {
    ...typography.micro,
    color: colors.textSoft,
  },
  errorText: {
    ...typography.micro,
    color: colors.danger,
  },
  hintWrap: {
    gap: 6,
    padding: 16,
    borderRadius: radii.md,
    backgroundColor: colors.surfaceMuted,
  },
  hintTitle: {
    ...typography.micro,
    color: colors.primaryStrong,
  },
  hintText: {
    ...typography.body,
    color: colors.textMuted,
  },
  successCard: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 12,
    padding: 16,
    borderRadius: radii.md,
    backgroundColor: colors.successSoft,
  },
  messageCopy: {
    flex: 1,
    gap: 2,
  },
  successTitle: {
    ...typography.body,
    color: colors.success,
    fontWeight: '800',
  },
  successText: {
    ...typography.micro,
    color: colors.textMuted,
  },
  failureCard: {
    padding: 16,
    borderRadius: radii.md,
    backgroundColor: colors.dangerSoft,
    gap: 4,
  },
  failureTitle: {
    ...typography.body,
    color: colors.danger,
    fontWeight: '800',
  },
  failureText: {
    ...typography.micro,
    color: colors.textMuted,
  },
  footnote: {
    ...typography.body,
    color: colors.textSoft,
    textAlign: 'center',
    paddingHorizontal: 18,
  },
});

export default VerificationScreen;
