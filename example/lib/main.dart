import 'package:ailia_llm/ailia_llm_model.dart';
import 'package:flutter/material.dart';

import 'utils/download_model.dart';
import 'utils/sample_model.dart';

void main() {
  runApp(const MyApp());
}

class MyApp extends StatefulWidget {
  const MyApp({super.key});

  @override
  State<MyApp> createState() => _MyAppState();
}

class _MyAppState extends State<MyApp> {
  List<String> _backends = [];
  String? _backend;
  String _variant = 'e2b';
  bool _useMtp = false;
  bool _running = false;
  String _response = '';

  @override
  void initState() {
    super.initState();
    try {
      _backends = AiliaLLMModel.getBackendList();
      if (_backends.isNotEmpty) {
        _backend = _backends.first;
      } else {
        _response = 'No inference backend is available.';
      }
    } catch (error) {
      _response = error.toString();
    }
  }

  Future<void> _run(String backend) async {
    setState(() {
      _running = true;
      _response = 'Downloading model files…';
    });

    try {
      final selected = resolveSampleBackend(backend);
      if (selected.backend != backend) {
        setState(() => _response = 'Model name unavailable. Using CPU…');
      }
      final model = selectSampleModel(selected.backend,
          soc: selected.soc, variant: _variant, useMtp: _useMtp);
      final target = await downloadModel(
          model.url(model.filename), model.filename,
          release: model.release);
      final assistantName = model.assistant;
      final assistant = assistantName == null
          ? null
          : await downloadModel(model.url(assistantName), assistantName,
              release: model.release);
      if (!mounted) return;
      setState(() => _response = 'Generating…');
      // Let the status paint before entering the synchronous native API.
      await WidgetsBinding.instance.endOfFrame;
      if (!mounted) return;

      final llm = AiliaLLMModel();
      try {
        final stopwatch = Stopwatch()..start();
        llm.open(target.path, model.context, backend: selected.backend);
        if (assistant != null) llm.openMtpModel(assistant.path, 3);

        final messages = <Map<String, dynamic>>[
          {'role': 'system', 'content': '語尾に「わん」をつけてください。'},
        ];
        for (final prompt in ['こんにちは。', '前回の回答を英語にしてください。']) {
          messages.add({'role': 'user', 'content': prompt});
          llm.setPrompt(messages);
          final reply = StringBuffer();
          String? delta;
          while ((delta = llm.generate()) != null) {
            reply.write(delta);
          }
          if (llm.contextFull()) throw StateError('Context full');
          messages.add({'role': 'assistant', 'content': reply.toString()});
        }

        stopwatch.stop();
        final conversation = messages
            .skip(1)
            .map((message) => '${message['role']}: ${message['content']}')
            .join('\n\n');
        final elapsed =
            (stopwatch.elapsedMilliseconds / 1000).toStringAsFixed(2);
        setState(() =>
            _response = '$conversation\n\n${selected.backend} • $elapsed s');
      } finally {
        llm.close();
      }
    } catch (error) {
      if (mounted) setState(() => _response = error.toString());
    } finally {
      if (mounted) setState(() => _running = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    final backend = _backend;
    return MaterialApp(
      home: Scaffold(
        appBar: AppBar(title: const Text('ailia LLM example')),
        body: ListView(
          padding: const EdgeInsets.all(16),
          children: [
            DropdownButton<String>(
              isExpanded: true,
              value: backend,
              items: _backends
                  .map((name) =>
                      DropdownMenuItem(value: name, child: Text(name)))
                  .toList(),
              onChanged:
                  _running ? null : (value) => setState(() => _backend = value),
            ),
            if (backend != null &&
                (isBackend(backend, BACKEND_NEURON) ||
                    isBackend(backend, BACKEND_HTP))) ...[
              DropdownButton<String>(
                value: _variant,
                items: const [
                  DropdownMenuItem(value: 'e2b', child: Text('Gemma 4 E2B')),
                  DropdownMenuItem(value: 'e4b', child: Text('Gemma 4 E4B')),
                ],
                onChanged: _running
                    ? null
                    : (value) => setState(() => _variant = value!),
              ),
              CheckboxListTile(
                title: const Text('Use MTP assistant'),
                value: _useMtp,
                onChanged: _running
                    ? null
                    : (checked) => setState(() => _useMtp = checked!),
              ),
            ],
            FilledButton(
              onPressed:
                  _running || backend == null ? null : () => _run(backend),
              child: const Text('Run inference'),
            ),
            SelectableText(_response),
          ],
        ),
      ),
    );
  }
}
