import 'dart:convert';
import 'dart:typed_data';
import 'package:http/http.dart' as http;
import 'package:shared_preferences/shared_preferences.dart';

class ApiService {
  static const String _defaultUrl = 'https://investigator-gonna-recovery-epa.trycloudflare.com'; // Public HTTPS Backend
  String _baseUrl = _defaultUrl;
  String? _token;

  String get baseUrl => _baseUrl;
  String? get token => _token;

  ApiService() {
    _loadSettings();
  }

  Future<void> _loadSettings() async {
    final prefs = await SharedPreferences.getInstance();
    final savedUrl = prefs.getString('api_base_url');
    // Guard against physical device trying to connect to localhost, 127.0.0.1, or expired tunnel URLs
    if (savedUrl != null &&
        savedUrl.trim().isNotEmpty &&
        !savedUrl.contains('127.0.0.1') &&
        !savedUrl.contains('localhost') &&
        !savedUrl.contains('library-mathematics-chassis-trademarks')) {
      _baseUrl = savedUrl.trim().replaceAll(RegExp(r'/+$'), '');
    } else {
      _baseUrl = _defaultUrl;
    }
    _token = prefs.getString('auth_token');
    _forceOffline = prefs.getBool('force_offline_mode') ?? false;
  }

  Future<void> setBaseUrl(String url) async {
    final trimmed = url.trim().replaceAll(RegExp(r'/+$'), '');
    // If user enters localhost or expired tunnel, revert to default public HTTPS URL
    if (trimmed.contains('127.0.0.1') || trimmed.contains('localhost') || trimmed.contains('library-mathematics-chassis-trademarks')) {
      _baseUrl = _defaultUrl;
    } else {
      _baseUrl = trimmed.isNotEmpty ? trimmed : _defaultUrl;
    }
    final prefs = await SharedPreferences.getInstance();
    await prefs.setString('api_base_url', _baseUrl);
  }

  Future<void> setToken(String? token) async {
    _token = token;
    final prefs = await SharedPreferences.getInstance();
    if (token != null) {
      await prefs.setString('auth_token', token);
    } else {
      await prefs.remove('auth_token');
    }
  }

  Map<String, String> _headers({bool json = true}) {
    final headers = <String, String>{};
    if (json) {
      headers['Content-Type'] = 'application/json';
    }
    if (_token != null) {
      headers['Authorization'] = 'Bearer $_token';
    }
    return headers;
  }

  // --- Connection Test & Health (Requirement 13) ---
  Future<Map<String, dynamic>> testAllConnections() async {
    final response = await http.post(
      Uri.parse('$_baseUrl/api/system/test-connections'),
      headers: _headers(),
    );
    if (response.statusCode == 200) {
      return jsonDecode(response.body);
    }
    throw Exception('Connection test failed with HTTP ${response.statusCode}');
  }

  Future<Map<String, dynamic>> getHealth() async {
    final response = await http.get(
      Uri.parse('$_baseUrl/api/health'),
      headers: _headers(),
    );
    if (response.statusCode == 200) {
      return jsonDecode(response.body);
    }
    throw Exception('Health check failed: HTTP ${response.statusCode}');
  }

  // --- Auth ---
  Future<Map<String, dynamic>> login(String username, String password) async {
    final response = await http.post(
      Uri.parse('$_baseUrl/api/auth/login'),
      headers: _headers(),
      body: jsonEncode({'username': username, 'password': password}),
    );
    if (response.statusCode == 200) {
      final data = jsonDecode(response.body);
      await setToken(data['token']);
      return data;
    }
    throw Exception('Login failed: ${response.body}');
  }

  Future<Map<String, dynamic>> register(String username, String email, String password) async {
    final response = await http.post(
      Uri.parse('$_baseUrl/api/auth/register'),
      headers: _headers(),
      body: jsonEncode({'username': username, 'email': email, 'password': password}),
    );
    if (response.statusCode == 200) {
      final data = jsonDecode(response.body);
      await setToken(data['token']);
      return data;
    }
    throw Exception('Registration failed: ${response.body}');
  }

  // --- Prediction & Enhancement (Requirement 2 & 3) ---
  Future<Map<String, dynamic>> predictImageBytes(
    Uint8List bytes,
    String filename, {
    bool enhance = false,
    String source = 'mobile',
  }) async {
    final request = http.MultipartRequest('POST', Uri.parse('$_baseUrl/api/predict'));
    if (_token != null) {
      request.headers['Authorization'] = 'Bearer $_token';
    }
    request.fields['enhance'] = enhance.toString();
    request.fields['source'] = source;
    request.files.add(
      http.MultipartFile.fromBytes('file', bytes, filename: filename),
    );

    final streamed = await request.send();
    final response = await http.Response.fromStream(streamed);
    if (response.statusCode == 200) {
      return jsonDecode(response.body);
    }
    if (response.statusCode == 502) {
      throw Exception('HTTP 502: Cloud gateway unreachable. Please enable On-Device Offline mode or verify backend connection.');
    }
    throw Exception('Inference request failed (HTTP ${response.statusCode})');
  }

  Future<Map<String, dynamic>> predictJson(String base64Image, {bool enhance = false, String source = 'mobile'}) async {
    final response = await http.post(
      Uri.parse('$_baseUrl/api/predict/json'),
      headers: _headers(),
      body: jsonEncode({
        'image_base64': base64Image,
        'enhance': enhance,
        'source': source,
      }),
    );
    if (response.statusCode == 200) {
      return jsonDecode(response.body);
    }
    if (response.statusCode == 502) {
      throw Exception('HTTP 502: Cloud gateway unreachable. Please enable On-Device Offline mode or verify backend connection.');
    }
    throw Exception('Prediction error: HTTP ${response.statusCode}');
  }

  // --- Real-time Camera Frame ---
  Future<Map<String, dynamic>> processCameraFrame(String base64Frame) async {
    final response = await http.post(
      Uri.parse('$_baseUrl/api/camera/frame'),
      headers: _headers(),
      body: jsonEncode({
        'image_base64': base64Frame,
        'source': 'mobile_camera',
      }),
    );
    if (response.statusCode == 200) {
      return jsonDecode(response.body);
    }
    throw Exception('Frame processing failed: ${response.body}');
  }

  // --- Image Enhancement Dedicated ---
  Future<Map<String, dynamic>> enhanceImageBytes(Uint8List bytes, String filename) async {
    final request = http.MultipartRequest('POST', Uri.parse('$_baseUrl/api/enhance'));
    if (_token != null) {
      request.headers['Authorization'] = 'Bearer $_token';
    }
    request.files.add(http.MultipartFile.fromBytes('file', bytes, filename: filename));

    final streamed = await request.send();
    final response = await http.Response.fromStream(streamed);
    if (response.statusCode == 200) {
      return jsonDecode(response.body);
    }
    throw Exception('Enhancement failed: ${response.body}');
  }

  // --- Environmental Simulator ---
  Future<Map<String, dynamic>> simulateDrift({
    required String imageBase64,
    String? preset,
    double rain = 0.0,
    double fog = 0.0,
    double glare = 0.0,
    double motionBlur = 0.0,
    double brightness = 0.0,
    double contrast = 1.0,
    double noise = 0.0,
  }) async {
    final response = await http.post(
      Uri.parse('$_baseUrl/api/simulate'),
      headers: _headers(),
      body: jsonEncode({
        'image_base64': imageBase64,
        'preset': preset,
        'rain': rain,
        'fog': fog,
        'glare': glare,
        'motion_blur': motionBlur,
        'brightness': brightness,
        'contrast': contrast,
        'noise': noise,
      }),
    );
    if (response.statusCode == 200) {
      return jsonDecode(response.body);
    }
    throw Exception('Simulation failed: ${response.body}');
  }

  // --- Weather ---
  Future<Map<String, dynamic>> getWeather() async {
    final response = await http.get(Uri.parse('$_baseUrl/api/weather'), headers: _headers());
    if (response.statusCode == 200) {
      return jsonDecode(response.body);
    }
    throw Exception('Weather fetch failed: ${response.body}');
  }

  // --- Drift & Degradation ---
  Future<Map<String, dynamic>> getDriftStatus() async {
    final response = await http.get(Uri.parse('$_baseUrl/api/drift/status'), headers: _headers());
    if (response.statusCode == 200) {
      return jsonDecode(response.body);
    }
    throw Exception('Drift status error: ${response.body}');
  }

  Future<Map<String, dynamic>> getDegradationStatus() async {
    final response = await http.get(Uri.parse('$_baseUrl/api/degradation/status'), headers: _headers());
    if (response.statusCode == 200) {
      return jsonDecode(response.body);
    }
    throw Exception('Degradation status error: ${response.body}');
  }

  // --- Models ---
  Future<List<dynamic>> getModels() async {
    final response = await http.get(Uri.parse('$_baseUrl/api/models'), headers: _headers());
    if (response.statusCode == 200) {
      return jsonDecode(response.body);
    }
    throw Exception('Models fetch error: ${response.body}');
  }

  // --- History ---
  Future<Map<String, dynamic>> getHistory({int limit = 50, int offset = 0}) async {
    final response = await http.get(
      Uri.parse('$_baseUrl/api/history?limit=$limit&offset=$offset'),
      headers: _headers(),
    );
    if (response.statusCode == 200) {
      return jsonDecode(response.body);
    }
    throw Exception('History error: ${response.body}');
  }

  // --- Analytics ---
  Future<Map<String, dynamic>> getAnalyticsSummary() async {
    final response = await http.get(Uri.parse('$_baseUrl/api/analytics/summary'), headers: _headers());
    if (response.statusCode == 200) {
      return jsonDecode(response.body);
    }
    throw Exception('Analytics error: ${response.body}');
  }

  // --- Dataset Stats & Benchmark Verification ---
  Future<Map<String, dynamic>> getDatasetStats() async {
    final response = await http.get(Uri.parse('$_baseUrl/api/dataset/stats'), headers: _headers());
    if (response.statusCode == 200) {
      return jsonDecode(response.body);
    }
    throw Exception('Dataset stats error: ${response.body}');
  }

  // --- Live Camera Detection (continuous streaming) ---
  Future<Map<String, dynamic>> liveDetect(String imageBase64) async {
    final response = await http.post(
      Uri.parse('$_baseUrl/api/camera/live-detect'),
      headers: _headers(),
      body: jsonEncode({'image_base64': imageBase64, 'source': 'android_live'}),
    );
    if (response.statusCode == 200) {
      return jsonDecode(response.body) as Map<String, dynamic>;
    }
    if (response.statusCode == 502) {
      throw Exception('HTTP 502: Cloud backend gateway temporarily unreachable.');
    }
    throw Exception('Live detect failed: HTTP ${response.statusCode}');
  }

  // --- Hybrid Offline / Online Connectivity & Sync ---
  bool _forceOffline = false;
  bool get forceOffline => _forceOffline;

  Future<void> setForceOffline(bool value) async {
    _forceOffline = value;
    final prefs = await SharedPreferences.getInstance();
    await prefs.setBool('force_offline_mode', value);
  }

  Future<bool> isBackendReachable() async {
    if (_forceOffline) return false;
    try {
      final res = await http.get(Uri.parse('$_baseUrl/api/health')).timeout(const Duration(seconds: 3));
      return res.statusCode == 200;
    } catch (_) {
      return false;
    }
  }

  Future<Map<String, dynamic>> syncBatch(List<Map<String, dynamic>> records) async {
    final response = await http.post(
      Uri.parse('$_baseUrl/api/sync/predictions'),
      headers: _headers(),
      body: jsonEncode({
        'client_name': 'Android Traffic Sign AI',
        'records': records,
      }),
    ).timeout(const Duration(seconds: 15));

    if (response.statusCode == 200) {
      return jsonDecode(response.body) as Map<String, dynamic>;
    }
    throw Exception('Sync failed: ${response.statusCode}');
  }
}
