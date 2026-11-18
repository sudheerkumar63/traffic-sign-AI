import 'package:flutter_test/flutter_test.dart';
import 'package:provider/provider.dart';
import 'package:traffic_sign_mobile/main.dart';
import 'package:traffic_sign_mobile/services/api_service.dart';

void main() {
  testWidgets('App renders HomeDashboardScreen smoke test', (WidgetTester tester) async {
    await tester.pumpWidget(
      MultiProvider(
        providers: [
          Provider<ApiService>(create: (_) => ApiService()),
        ],
        child: const TrafficSignMobileApp(),
      ),
    );

    // Initial pump
    await tester.pump();

    // Verify app bar title
    expect(find.text('Traffic Sign Monitor'), findsOneWidget);
    // Verify action button or quick action
    expect(find.text('Capture Sign'), findsOneWidget);
  });
}
