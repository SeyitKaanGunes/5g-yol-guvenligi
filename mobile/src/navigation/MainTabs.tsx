import React from 'react';
import { useWindowDimensions } from 'react-native';
import { createBottomTabNavigator } from '@react-navigation/bottom-tabs';
import { BellRing, LayoutGrid, Radar } from 'lucide-react-native';
import { useSafeAreaInsets } from 'react-native-safe-area-context';

import DashboardScreen from '../screens/DashboardScreen';
import EventsScreen from '../screens/EventsScreen';
import LiveScreen from '../screens/LiveScreen';
import { colors, radii, shadows } from '../theme/tokens';

export type MainTabParamList = {
  DashboardTab: undefined;
  LiveTab: undefined;
  EventsTab: undefined;
};

const Tab = createBottomTabNavigator<MainTabParamList>();

function renderTabIcon(
  routeName: keyof MainTabParamList,
  color: string,
  size: number,
  focused: boolean,
) {
  const actualSize = focused ? size + 2 : size;

  if (routeName === 'DashboardTab') {
    return <LayoutGrid color={color} size={actualSize} />;
  }

  if (routeName === 'LiveTab') {
    return <Radar color={color} size={actualSize} />;
  }

  return <BellRing color={color} size={actualSize} />;
}

function MainTabs() {
  const insets = useSafeAreaInsets();
  const { height, width } = useWindowDimensions();
  const isCompact = height < 900 || width < 390;

  return (
    <Tab.Navigator
      screenOptions={({ route }) => ({
        headerShown: false,
        tabBarShowLabel: true,
        tabBarActiveTintColor: colors.primary,
        tabBarInactiveTintColor: colors.textSoft,
        tabBarStyle: {
          position: 'absolute',
          left: isCompact ? 14 : 18,
          right: isCompact ? 14 : 18,
          bottom: Math.max(insets.bottom, isCompact ? 8 : 12),
          height: isCompact ? 66 : 72,
          borderRadius: radii.lg,
          paddingTop: 8,
          paddingBottom: Math.max(insets.bottom - 6, 8),
          backgroundColor: 'rgba(255,255,255,0.96)',
          borderTopWidth: 0,
          ...shadows.floating,
        },
        tabBarItemStyle: {
          marginHorizontal: 4,
          borderRadius: radii.md,
        },
        tabBarActiveBackgroundColor: colors.accentSoft,
        tabBarLabelStyle: {
          fontSize: isCompact ? 10 : 11,
          fontWeight: '700',
          letterSpacing: 0.2,
        },
      tabBarIcon: ({ color, size, focused }) =>
          renderTabIcon(route.name, color, size, focused),
      })}>
      <Tab.Screen
        component={DashboardScreen}
        name="DashboardTab"
        options={{ title: 'Ana Sayfa' }}
      />
      <Tab.Screen
        component={LiveScreen}
        name="LiveTab"
        options={{ title: 'Canlı' }}
      />
      <Tab.Screen
        component={EventsScreen}
        name="EventsTab"
        options={{ title: 'Olaylar' }}
      />
    </Tab.Navigator>
  );
}

export default MainTabs;
