import 'dart:io';

import 'package:http/http.dart' as http;
import 'package:path/path.dart' as p;
import 'package:path_provider/path_provider.dart';

Future<File> downloadModel(String url, String filename,
    {String? release}) async {
  final documents = await getApplicationDocumentsDirectory();
  final directory = await Directory(
    p.join(documents.path, 'ailia MODELS flutter', 'models', release),
  ).create(recursive: true);
  final file = File(p.join(directory.path, filename));
  if (await file.exists()) return file;

  final staging = await directory.createTemp('.download-');
  final temporary = File(p.join(staging.path, filename));
  final client = http.Client();
  try {
    final response = await client.send(http.Request('GET', Uri.parse(url)));
    if (response.statusCode != HttpStatus.ok) {
      throw HttpException('Download failed (HTTP ${response.statusCode})',
          uri: Uri.parse(url));
    }
    final output = temporary.openWrite();
    try {
      await output.addStream(response.stream);
    } finally {
      await output.close();
    }
    final expectedLength = response.contentLength;
    if (expectedLength != null && await temporary.length() != expectedLength) {
      throw HttpException('Incomplete download', uri: Uri.parse(url));
    }
    return await temporary.rename(file.path);
  } finally {
    client.close();
    await staging.delete(recursive: true);
  }
}
