import 'dart:io';
import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:image/image.dart' as img;
import 'package:image_picker/image_picker.dart';
import 'package:tflite_flutter/tflite_flutter.dart';

void main() {
  runApp(const MyApp());
}

class MyApp extends StatelessWidget {
  const MyApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      debugShowCheckedModeBanner: false,
      title: 'Handwriting Recognition',
      theme: ThemeData(
        colorScheme: ColorScheme.fromSeed(seedColor: Colors.blue),
        useMaterial3: true,
      ),
      home: const HandwritingHomePage(),
    );
  }
}

class HandwritingHomePage extends StatefulWidget {
  const HandwritingHomePage({super.key});

  @override
  State<HandwritingHomePage> createState() => _HandwritingHomePageState();
}

class _HandwritingHomePageState extends State<HandwritingHomePage> {
  final ImagePicker _picker = ImagePicker();

  Interpreter? _interpreter;
  File? _selectedImage;
  bool _isLoadingModel = true;
  bool _isPredicting = false;

  String _result = '-';
  double _confidence = 0.0;

  @override
  void initState() {
    super.initState();
    _loadModel();
  }

  @override
  void dispose() {
    _interpreter?.close();
    super.dispose();
  }

  Future<void> _loadModel() async {
    try {
      final interpreter = await Interpreter.fromAsset('assets/model.tflite');
      setState(() {
        _interpreter = interpreter;
        _isLoadingModel = false;
      });
    } catch (e) {
      setState(() {
        _isLoadingModel = false;
        _result = 'Gagal load model: $e';
      });
    }
  }

  Future<void> _pickAndPredict() async {
    if (_interpreter == null) return;

    final XFile? image = await _picker.pickImage(source: ImageSource.gallery);
    if (image == null) return;

    setState(() {
      _selectedImage = File(image.path);
      _isPredicting = true;
      _result = 'Memproses...';
      _confidence = 0.0;
    });

    try {
      final bytes = await image.readAsBytes();
      final input = _preprocessImage(bytes);
      final output = List.generate(1, (_) => List.filled(10, 0.0));

      _interpreter!.run(input, output);

      final probs = output[0];
      final bestIndex = _argMax(probs);
      final bestScore = probs[bestIndex] as double;

      setState(() {
        _result = 'Angka terdeteksi: $bestIndex';
        _confidence = bestScore;
        _isPredicting = false;
      });
    } catch (e) {
      setState(() {
        _result = 'Error: $e';
        _isPredicting = false;
      });
    }
  }

  /// Asumsi model MNIST:
  /// input 28x28 grayscale, nilai 0..1, 1 channel.
  /// Jika hasil kurang cocok, coba hapus baris `1.0 -`.
List<List<List<List<double>>>> _preprocessImage(Uint8List bytes) {
  final decoded = img.decodeImage(bytes);
  if (decoded == null) {
    throw Exception('Gambar tidak bisa dibaca.');
  }

  // 1) Grayscale
  final gray = img.grayscale(decoded);

  // 2) Hitung mean brightness
  final meanBrightness = _calculateMeanBrightness(gray);

  // 3) Kalau gambar terlalu terang, invert seperti Python
  if (meanBrightness > 127) {
    img.invert(gray);
  }

  // 4) Otsu threshold
  final threshold = _otsuThreshold(gray);

  // 5) Binarize
  final binary = img.Image.from(gray);
  for (int y = 0; y < gray.height; y++) {
    for (int x = 0; x < gray.width; x++) {
      final pixel = gray.getPixel(x, y);
      final value = pixel.r.toInt();
      final bin = value > threshold ? 255 : 0;
      binary.setPixelRgba(x, y, bin, bin, bin, 255);
    }
  }

  // 6) Resize ke 28x28
  // Ini mendekati cv2.resize(..., INTER_AREA)
  final resized = img.copyResize(
    binary,
    width: 28,
    height: 28,
    interpolation: img.Interpolation.linear,
  );

  // 7) Normalisasi 0..1
  final tensor = List.generate(1, (_) {
    return List.generate(28, (y) {
      return List.generate(28, (x) {
        final pixel = resized.getPixel(x, y);
        return [pixel.r / 255.0];
      });
    });
  });

  return tensor;
}

double _calculateMeanBrightness(img.Image image) {
  double sum = 0.0;
  final total = image.width * image.height;

  for (int y = 0; y < image.height; y++) {
    for (int x = 0; x < image.width; x++) {
      final pixel = image.getPixel(x, y);
      sum += pixel.r.toDouble();
    }
  }

  return sum / total;
}

int _otsuThreshold(img.Image image) {
  final hist = List<int>.filled(256, 0);
  final total = image.width * image.height;

  for (int y = 0; y < image.height; y++) {
    for (int x = 0; x < image.width; x++) {
      final pixel = image.getPixel(x, y);
      hist[pixel.r.toInt()]++;
    }
  }

  double sum = 0;
  for (int i = 0; i < 256; i++) {
    sum += i * hist[i];
  }

  double sumB = 0;
  int wB = 0;
  int wF = 0;

  double maxVariance = 0;
  int threshold = 0;

  for (int t = 0; t < 256; t++) {
    wB += hist[t];
    if (wB == 0) continue;

    wF = total - wB;
    if (wF == 0) break;

    sumB += t * hist[t];

    final mB = sumB / wB;
    final mF = (sum - sumB) / wF;

    final betweenVariance = wB * wF * (mB - mF) * (mB - mF);

    if (betweenVariance > maxVariance) {
      maxVariance = betweenVariance;
      threshold = t;
    }
  }

  return threshold;
}

  int _argMax(List<dynamic> values) {
    int bestIndex = 0;
    double bestValue = values[0] as double;

    for (int i = 1; i < values.length; i++) {
      final v = values[i] as double;
      if (v > bestValue) {
        bestValue = v;
        bestIndex = i;
      }
    }
    return bestIndex;
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text('Handwriting Recognition'),
      ),
      body: Center(
        child: _isLoadingModel
            ? const CircularProgressIndicator()
            : Padding(
                padding: const EdgeInsets.all(16),
                child: Column(
                  mainAxisAlignment: MainAxisAlignment.center,
                  children: [
                    Container(
                      width: 280,
                      height: 280,
                      decoration: BoxDecoration(
                        border: Border.all(color: Colors.blueGrey),
                        borderRadius: BorderRadius.circular(16),
                        color: Colors.grey.shade100,
                      ),
                      child: _selectedImage == null
                          ? const Center(
                              child: Text('Belum ada gambar'),
                            )
                          : ClipRRect(
                              borderRadius: BorderRadius.circular(16),
                              child: Image.file(
                                _selectedImage!,
                                fit: BoxFit.cover,
                              ),
                            ),
                    ),
                    const SizedBox(height: 24),
                    Text(
                      _result,
                      style: const TextStyle(
                        fontSize: 22,
                        fontWeight: FontWeight.bold,
                      ),
                    ),
                    const SizedBox(height: 8),
                    Text(
                      'Confidence: ${(_confidence * 100).toStringAsFixed(2)}%',
                      style: const TextStyle(fontSize: 16),
                    ),
                    const SizedBox(height: 24),
                    ElevatedButton.icon(
                      onPressed: _isPredicting ? null : _pickAndPredict,
                      icon: const Icon(Icons.image),
                      label: Text(_isPredicting ? 'Memproses...' : 'Upload Foto'),
                    ),
                  ],
                ),
              ),
      ),
    );
  }
}