import 'package:flutter/material.dart';
import 'package:provider/provider.dart';

import 'services/api_service.dart';
import 'services/offline_inference_service.dart';
import 'screens/login_screen.dart';
import 'screens/home_dashboard_screen.dart';
import 'screens/camera_recognition_screen.dart';
import 'screens/image_enhancement_screen.dart';
import 'screens/simulator_screen.dart';
import 'screens/drift_status_screen.dart';
import 'screens/model_status_screen.dart';
import 'screens/prediction_history_screen.dart';
import 'screens/weather_screen.dart';
import 'screens/settings_screen.dart';
import 'screens/live_camera_screen.dart';

void main() async {
  WidgetsFlutterBinding.ensureInitialized();
  try {
    await OfflineInferenceService().initialize();
  } catch (e) {
    print('Failed to pre-initialize offline model: $e');
  }
  runApp(
    MultiProvider(
      providers: [
        Provider<ApiService>(create: (_) => ApiService()),
        Provider<OfflineInferenceService>(create: (_) => OfflineInferenceService()),
      ],
      child: const TrafficSignMobileApp(),
    ),
  );
}

class TrafficSignMobileApp extends StatelessWidget {
  const TrafficSignMobileApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Traffic Sign AI',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        useMaterial3: true,
        brightness: Brightness.dark,
        scaffoldBackgroundColor: const Color(0xFF070B14),
        primaryColor: const Color(0xFF007DFE),
        colorScheme: const ColorScheme.dark(
          primary: Color(0xFF007DFE),
          secondary: Color(0xFF00E5FF),
          surface: Color(0xFF0E1626),
          surfaceContainerHighest: Color(0xFF152238),
          outline: Color(0xFF1E2F4D),
          outlineVariant: Color(0xFF142034),
        ),
        appBarTheme: const AppBarTheme(
          backgroundColor: Color(0xFF0A101D),
          elevation: 0,
          scrolledUnderElevation: 0,
          centerTitle: false,
          iconTheme: IconThemeData(color: Colors.white),
          titleTextStyle: TextStyle(
            fontSize: 16,
            fontWeight: FontWeight.w700,
            color: Colors.white,
            letterSpacing: 0.2,
          ),
        ),
        cardTheme: CardThemeData(
          color: const Color(0xFF0E1626),
          elevation: 0,
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(16),
            side: const BorderSide(color: Color(0xFF1E2F4D), width: 1),
          ),
        ),
        elevatedButtonTheme: ElevatedButtonThemeData(
          style: ElevatedButton.styleFrom(
            elevation: 0,
            shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(12)),
            textStyle: const TextStyle(fontWeight: FontWeight.w600),
          ),
        ),
        outlinedButtonTheme: OutlinedButtonThemeData(
          style: OutlinedButton.styleFrom(
            shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(12)),
            side: const BorderSide(color: Color(0xFF1E2F4D)),
            textStyle: const TextStyle(fontWeight: FontWeight.w600),
          ),
        ),
        snackBarTheme: SnackBarThemeData(
          backgroundColor: const Color(0xFF0E1626),
          contentTextStyle: const TextStyle(color: Colors.white, fontSize: 13),
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(12),
            side: const BorderSide(color: Color(0xFF1E2F4D)),
          ),
          behavior: SnackBarBehavior.floating,
        ),
        fontFamily: 'Roboto',
      ),
      initialRoute: '/home',
      routes: {
        '/login': (context) => const LoginScreen(),
        '/home': (context) => const HomeDashboardScreen(),
        '/camera': (context) => const CameraRecognitionScreen(),
        '/enhancement': (context) => const ImageEnhancementScreen(),
        '/simulator': (context) => const SimulatorScreen(),
        '/drift': (context) => const DriftStatusScreen(),
        '/models': (context) => const ModelStatusScreen(),
        '/history': (context) => const PredictionHistoryScreen(),
        '/weather': (context) => const WeatherScreen(),
        '/settings': (context) => const SettingsScreen(),
        '/live_camera': (context) => const LiveCameraScreen(),
      },
    );
  }
}
