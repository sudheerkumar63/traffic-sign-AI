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
        brightness: Brightness.dark,
        scaffoldBackgroundColor: const Color(0xFF090D16),
        primaryColor: const Color(0xFF0C8EE9),
        colorScheme: const ColorScheme.dark(
          primary: Color(0xFF0C8EE9),
          secondary: Color(0xFF38BDF8),
          surface: Color(0xFF131B2E),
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
