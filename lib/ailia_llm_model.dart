import 'dart:ffi';
import 'dart:convert';
import 'dart:typed_data';
import 'dart:io';
import 'package:ffi/ffi.dart';

import 'ailia_llm.dart' as ailia_llm_dart;

/// Uses the default GGUF weight layout for the selected backend.
const int MEMORY_MODE_DEFAULT = ailia_llm_dart.AILIA_LLM_MEMORY_MODE_DEFAULT;

/// Disables CPU weight repacking for GGUF models to reduce memory use.
const int MEMORY_MODE_LOW = ailia_llm_dart.AILIA_LLM_MEMORY_MODE_LOW;

/// Selects the CPU backend.
const String BACKEND_CPU = "CPU";

/// Selects the first available Vulkan backend.
const String BACKEND_VULKAN = "Vulkan";

/// Selects the first available Metal backend.
const String BACKEND_METAL = "Metal";

/// Selects the first available OpenCL backend.
const String BACKEND_OPENCL = "OpenCL";

/// Selects the Qualcomm Hexagon HTP backend provided by QNN.
const String BACKEND_HTP = "HTP (QNN)";

/// Selects the MediaTek NPU backend provided by Neuron Adapter.
const String BACKEND_NEURON = "Neuron Adapter";

/// Returns unique display names for the backends in [names].
///
/// Repeated names receive their native list index, such as `Metal: GPU [0]`.
/// Unique names and the original backend order are preserved.
List<String> disambiguateBackendNames(List<String> names) {
  final counts = <String, int>{};
  for (final name in names) {
    counts[name] = (counts[name] ?? 0) + 1;
  }
  return [
    for (int i = 0; i < names.length; ++i)
      counts[names[i]]! > 1 ? '${names[i]} [$i]' : names[i],
  ];
}

/// Returns the platform-specific native library name, or `internal` for iOS.
String _ailiaCommonGetLlmPath() {
  if (Platform.isAndroid || Platform.isLinux) {
    return 'libailia_llm.so';
  }
  if (Platform.isMacOS) {
    return 'libailia_llm.dylib';
  }
  if (Platform.isWindows) {
    return 'ailia_llm.dll';
  }
  return 'internal';
}

/// Loads the native library at [path], or uses the current process on iOS.
/// Throws if the requested dynamic library cannot be opened.
DynamicLibrary _ailiaCommonGetLibrary(String path) {
  final DynamicLibrary library;
  if (Platform.isIOS) {
    library = DynamicLibrary.process();
  } else {
    library = DynamicLibrary.open(path);
  }
  return library;
}

typedef VkEnumerateInstanceVersionNative = Int32 Function(
    Pointer<Uint32> apiVersion);
typedef VkEnumerateInstanceVersionDart = int Function(
    Pointer<Uint32> apiVersion);

/// Manages a native LLM instance for text, image, audio and tool generation.
///
/// Call [open], set a prompt, then call [generate] until it returns null.
/// Release the instance with [close] when it is no longer needed.
/// When using QNN, call [close] on the same native thread that called [open].
class AiliaLLMModel {
  static List<String> _backend = List<String>.empty();
  static List<String> _backendTypes = List<String>.empty();
  static DynamicLibrary? _sharedLibrary;
  static ailia_llm_dart.ailiaLlmFFI? _sharedApi;

  /// Lazily loads and caches the native library and its shared FFI bindings.
  static ailia_llm_dart.ailiaLlmFFI _getApi() {
    _sharedLibrary ??= _ailiaCommonGetLibrary(_ailiaCommonGetLlmPath());
    return _sharedApi ??= ailia_llm_dart.ailiaLlmFFI(_sharedLibrary!);
  }

  Pointer<Pointer<ailia_llm_dart.AILIALLM>> pLLm = nullptr;
  dynamic dllHandle;
  bool _contextFull = false;
  bool? _qnnGraphSwitching;
  int _numThreads = 0;
  int _memoryMode = MEMORY_MODE_DEFAULT;
  Uint8List _buf = Uint8List(0);
  String _beforeText = "";
  bool _multimodalProjectorOpened = false;

  /// Creates an unopened model; call [open] before setting prompts or generating.
  AiliaLLMModel() {}

  /// Returns the native error detail for this model.
  /// Returns an empty string if the instance or its error detail is unavailable.
  String getErrorDetail() {
    if (pLLm == nullptr || pLLm.value == nullptr) return '';
    final detail = dllHandle.ailiaLLMGetErrorDetail(pLLm.value) as Pointer<Char>;
    return detail == nullptr ? '' : detail.cast<Utf8>().toDartString();
  }

  /// Returns the device artifact stem (for example, `sm8475`) without opening
  /// a model. Throws if QNN is unavailable or the device is unsupported.
  static String getQNNModelName() {
    final api = _getApi();
    final output = calloc<Pointer<Char>>();
    try {
      final status = api.ailiaLLMGetQNNModelName(output);
      if (status != ailia_llm_dart.AILIA_LLM_STATUS_SUCCESS) {
        throw StateError('Failed to get QNN model name. Status: $status');
      }
      if (output.value == nullptr) {
        throw StateError('QNN model name is null');
      }
      return output.value.cast<Utf8>().toDartString();
    } finally {
      // The returned string belongs to the library; copy it before freeing output.
      calloc.free(output);
    }
  }

  /// Returns the device's QNN or Neuron model identifier without opening a model.
  static String getModelName() {
    final api = _getApi();
    final output = calloc<Pointer<Char>>();
    try {
      final status = api.ailiaLLMGetModelName(output);
      if (status != ailia_llm_dart.AILIA_LLM_STATUS_SUCCESS) {
        throw StateError('Failed to get model name. Status: $status');
      }
      if (output.value == nullptr) {
        throw StateError('Model name is null');
      }
      return output.value.cast<Utf8>().toDartString();
    } finally {
      calloc.free(output);
    }
  }

  /// Returns whether the Vulkan loader reports support for Vulkan 1.1 or later.
  /// Returns false if the loader or version query is unavailable or fails.
  /// This checks the loader version, not a particular device's capabilities.
  static bool checkVulkanVersion() {
    try {
      final DynamicLibrary vulkanLib = Platform.isWindows
          ? DynamicLibrary.open('vulkan-1.dll')
          : DynamicLibrary.open('libvulkan.so');
      final VkEnumerateInstanceVersionDart vkEnumerateInstanceVersion =
          vulkanLib.lookupFunction<VkEnumerateInstanceVersionNative,
              VkEnumerateInstanceVersionDart>('vkEnumerateInstanceVersion');
      final Pointer<Uint32> apiVersion = calloc<Uint32>();
      final int result = vkEnumerateInstanceVersion(apiVersion);
      bool available = false;
      if (result == 0) {
        final int version = apiVersion.value;
        final int variant = (version >> 29);
        final int major = (version >> 22) & 0x7F;
        final int minor = (version >> 12) & 0x3FF;
        available = variant == 0 && (major > 1 || (major == 1 && minor >= 1));
        //print("Vulkan version ${major}.${minor}");
      }
      calloc.free(apiVersion);
      return available;
    } on Exception {
    } on ArgumentError {}
    return false;
  }

  /// Returns a cached, unmodifiable list of available backend display names.
  ///
  /// Names follow native backend order and may include a device name and index.
  /// Pass a returned name to [open] to select that device explicitly.
  /// Throws if the native library cannot be loaded or backend discovery fails.
  static List<String> getBackendList() {
    if (_backend.isNotEmpty) {
      return List<String>.unmodifiable(_backend);
    }
    final api = _getApi();
    final count = calloc<UnsignedInt>();
    try {
      final status = api.ailiaLLMGetBackendCount(count);
      if (status != ailia_llm_dart.AILIA_LLM_STATUS_SUCCESS) {
        throw Exception('ailiaLLMGetBackendCount returned $status');
      }
      final names = <String>[];
      final types = <String>[];
      final name = calloc<Pointer<Char>>();
      try {
        for (int i = 0; i < count.value; ++i) {
          final status = api.ailiaLLMGetBackendName(name, i);
          if (status != ailia_llm_dart.AILIA_LLM_STATUS_SUCCESS ||
              name.value == nullptr) {
            throw Exception('ailiaLLMGetBackendName returned $status');
          }
          final nativeName = name.value.cast<Utf8>().toDartString();
          // ggml calls its Metal registry "MTL"; keep Flutter's public name.
          final type = nativeName == 'MTL' ? BACKEND_METAL : nativeName;
          types.add(type);
          final deviceStatus = api.ailiaLLMGetBackendDeviceName(name, i);
          if (deviceStatus != ailia_llm_dart.AILIA_LLM_STATUS_SUCCESS ||
              name.value == nullptr) {
            throw Exception('ailiaLLMGetBackendDeviceName returned $deviceStatus');
          }
          final deviceName = name.value.cast<Utf8>().toDartString();
          names.add(type == BACKEND_CPU ? type : '$type: $deviceName');
        }
      } finally {
        calloc.free(name);
      }
      _backend = disambiguateBackendNames(names);
      _backendTypes = types;
      return List<String>.unmodifiable(_backend);
    } finally {
      calloc.free(count);
    }
  }

  /// Sets the CPU thread count before [open].
  /// [nThreads] is 0 for automatic selection, which is also the default.
  /// On Android, automatic selection uses performance (big/prime) cores,
  /// falling back to the existing core-count heuristic if topology is unavailable.
  /// Target decode/prefill, assistant and VLM/ALM CPU inference threads share this value.
  /// Throws an [ArgumentError] for values outside 0..INT_MAX, or an [Exception]
  /// if the model is already open or the native operation fails.
  void setNumThreads(int nThreads) {
    if (nThreads < 0 || nThreads > 0x7fffffff) {
      throw ArgumentError.value(nThreads, 'nThreads', 'must be between 0 and INT_MAX');
    }
    if (pLLm != nullptr && pLLm.value != nullptr) {
      final status = dllHandle.ailiaLLMSetNumThreads(pLLm.value, nThreads);
      if (status != ailia_llm_dart.AILIA_LLM_STATUS_SUCCESS) {
        throw Exception('ailiaLLMSetNumThreads returned an error status $status');
      }
    }
    _numThreads = nThreads;
  }

  /// Sets the memory mode.
  ///
  /// Call this method before [open] with [MEMORY_MODE_DEFAULT] or [MEMORY_MODE_LOW].
  /// The mode applies to the GGUF target and MTP assistant and persists
  /// across [close]. Speed and generated tokens may change.
  void setMemoryMode(int mode) {
    if (mode != MEMORY_MODE_DEFAULT && mode != MEMORY_MODE_LOW) {
      throw ArgumentError.value(mode, 'mode', 'Invalid memory mode');
    }
    if (pLLm != nullptr && pLLm.value != nullptr) {
      final status = dllHandle.ailiaLLMSetMemoryMode(pLLm.value, mode);
      if (status != ailia_llm_dart.AILIA_LLM_STATUS_SUCCESS) {
        throw Exception('ailiaLLMSetMemoryMode returned an error status $status');
      }
    }
    _memoryMode = mode;
  }

  /// Configures QNN graph switching before [open]; disabled by default.
  /// [enable] selects whether graph switching is enabled.
  /// Applies to LLM, MTP, vision and audio graphs.
  /// When disabled (default), contexts are retained to prioritize speed. The LLM context is
  /// loaded with the MTP context when the MTP model is opened, or otherwise on the first
  /// generation or before the first vision or audio input. When enabled, contexts are loaded when
  /// needed and released when switching between media and the LLM to reduce memory usage,
  /// but reloading may increase processing time. In both modes, vision and audio contexts
  /// are loaded on first use. Enable this on devices with limited memory (e.g. VLM on SM8475).
  /// The setting is retained across [close] and applied when [open] creates the
  /// native instance. Disabling succeeds even when QNN is unavailable. Enabling
  /// in that environment causes [open] to throw an [Exception] with
  /// `AILIA_LLM_STATUS_UNIMPLEMENTED`. Calling this on an open model throws with
  /// `AILIA_LLM_STATUS_INVALID_STATE`.
  void setQNNGraphSwitching(bool enable) {
    if (pLLm != nullptr && pLLm.value != nullptr) {
      final status = dllHandle.ailiaLLMSetQNNGraphSwitching(pLLm.value, enable ? 1 : 0);
      if (status != ailia_llm_dart.AILIA_LLM_STATUS_SUCCESS) {
        throw Exception('ailiaLLMSetQNNGraphSwitching returned an error status $status');
      }
    }
    _qnnGraphSwitching = enable;
  }

  /// Opens a GGUF model or a SoC-specific `.qnn` or `.neuron` text package.
  /// With no backend argument, GGUF uses automatic GPU fitting with CPU
  /// fallback, `.qnn` selects HTP (QNN), and `.neuron` selects Neuron Adapter.
  /// On Linux ARM64 with NXP i.MX95, pass `Neutron` to run Gemma 4 E2B IT and
  /// E4B IT Q4_K_M GGUF models on the NPU.
  /// Explicit Metal/GPU selection still fits layers to available memory, but
  /// requires some GPU offload.
  /// Use [openMultimodalProjectorFile] afterwards for vision or audio.
  /// [modelPath] is the model file path; [nCtx] is the context size in tokens.
  /// A context size of zero selects the package/model default, or 8192 tokens on NXP Neutron.
  /// [backend] accepts a name from [getBackendList] or a backend constant;
  /// a constant selects the first matching device, and an empty string selects
  /// automatically. Any existing instance is closed before opening the model.
  /// Throws if the backend is unavailable or native initialization fails.
  ///
  /// Creates the native instance on the calling thread. When using QNN, call
  /// [close] on that same native thread. Reopening an existing QNN instance must
  /// also use that thread.
  void open(String modelPath, int nCtx, {String backend = ""}) {
    if (pLLm != nullptr) {
      close();
    }

    // Reset multimodal projector state when opening a new model
    _multimodalProjectorOpened = false;

    final List<String> backendList = getBackendList();
    if (backendList.isEmpty) {
      throw Exception('ailiaLLM no available backend found');
    }
    // The native API chooses GGUF GPU/CPU placement, QNN HTP, or Neuron by format
    // when the caller did not explicitly select a backend.
    final automatic = backend.isEmpty;
    var backendIdx = automatic ? -1 : backendList.indexOf(backend);
    if (!automatic && backendIdx < 0) {
      backendIdx = _backendTypes.indexOf(backend);
    }
    if (!automatic && backendIdx < 0) {
      throw Exception('ailiaLLM backend not found: $backend');
    }
    dllHandle = _getApi();

    pLLm = malloc<Pointer<ailia_llm_dart.AILIALLM>>();
    pLLm.value = nullptr;

    var status = dllHandle.ailiaLLMCreate(pLLm);
    if (status != 0) {
      close();
      throw Exception("ailiaLLMCreate returned an error status $status");
    }

    status = dllHandle.ailiaLLMSetNumThreads(pLLm.value, _numThreads);
    if (status != 0) {
      close();
      throw Exception('ailiaLLMSetNumThreads returned an error status $status');
    }

    if (_memoryMode != MEMORY_MODE_DEFAULT) {
      try {
        setMemoryMode(_memoryMode);
      } catch (_) {
        close();
        rethrow;
      }
    }

    if (_qnnGraphSwitching != null) {
      status = dllHandle.ailiaLLMSetQNNGraphSwitching(
          pLLm.value, _qnnGraphSwitching! ? 1 : 0);
      if (status != 0) {
        close();
        throw Exception('ailiaLLMSetQNNGraphSwitching returned an error status $status');
      }
    }

    if (!automatic) {
      status = dllHandle.ailiaLLMSetBackend(pLLm.value, backendIdx);
      if (status != 0) {
        close();
        throw Exception('ailiaLLMSetBackend returned an error status $status');
      }
    }

    if (Platform.isWindows) {
      Pointer<WChar> path = modelPath.toNativeUtf16().cast<WChar>();
      status = dllHandle.ailiaLLMOpenModelFileW(pLLm.value, path, nCtx);
      malloc.free(path);
    } else {
      Pointer<Char> path = modelPath.toNativeUtf8().cast<Char>();
      status = dllHandle.ailiaLLMOpenModelFileA(pLLm.value, path, nCtx);
      malloc.free(path);
    }
    if (status != 0) {
      final detail = getErrorDetail();
      close();
      throw Exception("ailiaLLMOpenModelFile failed ($status) $detail");
    }
  }

  /// Open an MTP assistant and enable draft/target verification decoding.
  /// Use the matching Gemma 4 assistant in GGUF, `.qnn`, or `.neuron` format.
  /// Call once after [open] and before setting a prompt.
  /// [assistantPath] is the assistant model file path.
  /// [nDraft] must be at least 1. Use 3 for Gemma 4 Neuron Adapter models.
  /// QNN supports up to 3 draft tokens.
  /// Throws an [ArgumentError] if [nDraft] is not a positive unsigned 32-bit
  /// integer, or an [Exception] if the target is unopened or loading fails.
  void openMtpModel(String assistantPath, int nDraft) {
    if (pLLm == nullptr || pLLm.value == nullptr) {
      throw Exception("ailia LLM not initialized.");
    }
    if (nDraft <= 0 || nDraft > 0xffffffff) {
      throw ArgumentError.value(nDraft, 'nDraft', 'must be a positive unsigned 32-bit integer');
    }
    final Pointer path = Platform.isWindows
        ? assistantPath.toNativeUtf16().cast<WChar>()
        : assistantPath.toNativeUtf8().cast<Char>();
    try {
      final status = Platform.isWindows
          ? dllHandle.ailiaLLMOpenMtpModelFileW(pLLm.value, path.cast<WChar>(), nDraft)
          : dllHandle.ailiaLLMOpenMtpModelFileA(pLLm.value, path.cast<Char>(), nDraft);
      if (status != ailia_llm_dart.AILIA_LLM_STATUS_SUCCESS) {
        throw Exception(
            "ailiaLLMOpenMtpModelFile failed ($status) ${getErrorDetail()}");
      }
    } finally {
      malloc.free(path);
    }
  }

  /// Destroys the native model and releases its instance handle and projector.
  /// Safe to call repeatedly, including before [open].
  ///
  /// When using QNN, this method must be called on the same native thread that
  /// called [open]. Moving only resource release to another thread, such as the
  /// UI thread, may cause `QnnDevice_create failed: code 14001` when QNN is
  /// subsequently used on a different thread.
  void close() {
    if (pLLm != nullptr) {
      if (pLLm.value != nullptr) {
        dllHandle.ailiaLLMDestroy(pLLm.value);
        pLLm.value = nullptr;
      }
      malloc.free(pLLm);
      pLLm = nullptr;
    }
    // Reset multimodal projector state when closing the model
    _multimodalProjectorOpened = false;
  }

  /// Sets token sampling parameters after [open] and before setting a prompt.
  ///
  /// [top_k] limits the number of candidate tokens; [top_p] controls their
  /// cumulative probability threshold; [temp] is the sampling temperature;
  /// [dist] is the random seed. Native defaults are 40, 0.9, 0.4 and 1234.
  /// Throws if the model is unopened or the native operation fails.
  void setSamplingParams(int top_k, double top_p, double temp, int dist) {
    if (pLLm == nullptr) {
      throw Exception("ailia LLM not initialized.");
    }

    var status = dllHandle.ailiaLLMSetSamplingParams(
        pLLm.value, top_k, top_p, temp, dist);
    if (status != ailia_llm_dart.AILIA_LLM_STATUS_SUCCESS) {
      throw Exception("ailiaLLMGenerate returned an error status $status");
    }
  }

  /// Enable or disable thinking (reasoning output).
  /// Controls whether thinking models (e.g. Gemma4) output their reasoning process.
  /// [enable] selects whether reasoning output is enabled.
  /// Call after [open] and before [setPrompt] or [setPromptJson].
  /// Throws if the model is unopened or the native operation fails.
  void setThinking(bool enable) {
    if (pLLm == nullptr) {
      throw Exception("ailia LLM not initialized.");
    }

    var status = dllHandle.ailiaLLMSetThinking(pLLm.value, enable ? 1 : 0);
    if (status != ailia_llm_dart.AILIA_LLM_STATUS_SUCCESS) {
      throw Exception("ailiaLLMSetThinking returned an error status $status");
    }
  }

  /// Returns whether [messages] contains a non-empty `media_data` list.
  /// Missing, null and empty media lists select the text-only path.
  bool _hasMediaData(List<Map<String, dynamic>> messages) {
    for (var message in messages) {
      if (message.containsKey('media_data') && message['media_data'] != null) {
        final mediaData = message['media_data'];
        if (mediaData is List && mediaData.isNotEmpty) {
          return true;
        }
      }
    }
    return false;
  }

  /// Set the tool (function) definitions for tool use (function calling).
  ///
  /// [tools] is an OpenAI-compatible list of tool definitions, e.g.
  /// ```dart
  /// llm.setTools([
  ///   {
  ///     'type': 'function',
  ///     'function': {
  ///       'name': 'get_weather',
  ///       'description': 'Get the current weather',
  ///       'parameters': {
  ///         'type': 'object',
  ///         'properties': {'city': {'type': 'string'}},
  ///         'required': ['city'],
  ///       },
  ///     },
  ///   },
  /// ]);
  /// ```
  /// Pass null or an empty list to clear the tools.
  ///
  /// The tools are rendered into the prompt through the chat template on the
  /// next [setPromptJson] call, the output is constrained to the tool call syntax,
  /// and the buffered output can be retrieved with [getResponseJson].
  ///
  /// While tools are set, setPrompt fails with INVALID_STATE. Use setPromptJson
  /// and getResponseJson. Deltas remain available for streaming previews.
  ///
  /// Available for models whose chat template supports tool calling (e.g. Gemma 4).
  /// Call after [open]; throws if the instance is unopened, the definitions
  /// cannot be serialized to JSON, or the native operation fails.
  void setTools(List<Map<String, dynamic>>? tools) {
    if (pLLm == nullptr) {
      throw Exception("ailia LLM not initialized.");
    }

    int status;
    if (tools == null || tools.isEmpty) {
      status = dllHandle.ailiaLLMSetTools(pLLm.value, nullptr);
    } else {
      Pointer<Char> toolsJson = jsonEncode(tools).toNativeUtf8().cast<Char>();
      status = dllHandle.ailiaLLMSetTools(pLLm.value, toolsJson);
      malloc.free(toolsJson);
    }
    if (status != ailia_llm_dart.AILIA_LLM_STATUS_SUCCESS) {
      throw Exception("ailiaLLMSetTools returned an error status $status");
    }
  }

  /// Convert the content of a message to the string passed to the native API.
  /// For role `tool`, non-string content is serialized as JSON.
  /// Other roles require string content; invalid content throws.
  String _messageContent(Map<String, dynamic> message) {
    final content = message['content'];
    if (message['role'] == 'tool' && content is! String) {
      return jsonEncode(content);
    }
    return content as String;
  }

  /// Sets structured JSON history, required with tools. User content arrays
  /// support text and image or audio with file_path or base64 data. Load a
  /// matching projector first; submit image and audio in separate prompts.
  /// [messages] is the complete conversation history, including assistant tool
  /// calls and tool results with matching `tool_call_id` values when applicable.
  /// Resets streaming text on success. Throws if the model is unopened, JSON
  /// encoding fails, or the native operation fails (including context overflow).
  /// Use [contextFull] to inspect whether the prompt exceeded the context.
  void setPromptJson(List<Map<String, dynamic>> messages) {
    if (pLLm == nullptr) throw Exception("ailia LLM not initialized.");
    final text = jsonEncode(messages).toNativeUtf8();
    try {
      final status = dllHandle.ailiaLLMSetPromptJson(pLLm.value, text.cast<Char>());
      _contextFull = status == ailia_llm_dart.AILIA_LLM_STATUS_CONTEXT_FULL;
      if (status != 0) throw Exception("SetPromptJson failed: $status");
      _buf = Uint8List(0);
      _beforeText = "";
    } finally { malloc.free(text); }
  }

  /// Returns the buffered assistant message as a decoded JSON object.
  ///
  /// After generation completes for [setPromptJson], append this object to the
  /// history. It can include `tool_calls`; delta concatenation is unnecessary.
  /// Throws if the model is unopened, retrieval fails or the JSON is invalid.
  Map<String, dynamic> getResponseJson() {
    if (pLLm == nullptr) throw Exception("ailia LLM not initialized.");
    final size = calloc<UnsignedInt>();
    try {
      int status = dllHandle.ailiaLLMGetResponseJsonSize(pLLm.value, size);
      if (status != 0) throw Exception("GetResponseJsonSize failed: $status");
      final output = malloc<Char>(size.value);
      try {
        status = dllHandle.ailiaLLMGetResponseJson(pLLm.value, output, size.value);
        if (status != 0) throw Exception("GetResponseJson failed: $status");
        return jsonDecode(output.cast<Utf8>().toDartString()) as Map<String, dynamic>;
      } finally { malloc.free(output); }
    } finally { calloc.free(size); }
  }

  /// Sets the complete conversation history for text or multimodal generation.
  ///
  /// Each entry in [messages] requires string `role` and `content` fields.
  /// Media entries use a non-empty `media_data` list and `<__media__>` content
  /// placeholders. Each attachment requires `media_type` (`image` or `audio`)
  /// and exactly one of a non-empty `file_path` or a non-empty `data` byte list
  /// ([Uint8List] or `List<int>`); optional `width` and `height` default to zero.
  /// Load a matching projector with [openMultimodalProjectorFile] before
  /// submitting media. Missing, null or empty media lists use the text-only API.
  ///
  /// Resets streaming text for the new prompt. If the context is full, sets
  /// [contextFull] and returns; other failures throw. Throws for an unopened
  /// model, invalid messages or media without a loaded projector.
  /// While tools are configured with [setTools], use [setPromptJson] instead.
  void setPrompt(List<Map<String, dynamic>> messages) {
    if (pLLm == nullptr) {
      throw Exception("ailia LLM not initialized.");
    }

    bool hasMedia = _hasMediaData(messages);

    // If media_data exists, check that the multimodal projector is loaded
    if (hasMedia) {
      if (!_multimodalProjectorOpened) {
        throw Exception(
            "media_data was provided but multimodal projector is not loaded. "
            "Call openMultimodalProjectorFile() first to enable multimodal generation.");
      }
      // Use multimodal path
      _setMultimodalPromptInternal(messages);
    } else {
      // Use text-only path
      _setTextPromptInternal(messages);
    }
  }

  /// Converts [messages] to native text messages and submits the prompt.
  /// Resets streaming state, records context overflow and frees temporary data.
  /// Throws for missing message fields or other native errors.
  void _setTextPromptInternal(List<Map<String, dynamic>> messages) {
    // Allocate an array of ailia_llm_chat_message_t and initialize it
    // with the messages data.
    final messagesPtr =
        calloc<ailia_llm_dart.AILIALLMChatMessage>(messages.length);

    try {
      for (var i = 0; i < messages.length; i++) {
        if (!messages[i].containsKey("content")) {
          throw Exception("missing 'content' property");
        }
        if (!messages[i].containsKey("role")) {
          throw Exception("missing 'role' property");
        }

        final content = _messageContent(messages[i]);
        final role = messages[i]['role'] as String;
        final p = messagesPtr[i];

        p.content = content.toNativeUtf8().cast<Char>();
        p.role = role.toNativeUtf8().cast<Char>();
      }

      _contextFull = false;
      _buf = Uint8List(0);
      _beforeText = "";

      int status =
          dllHandle.ailiaLLMSetPrompt(pLLm.value, messagesPtr, messages.length);
      if (status != ailia_llm_dart.AILIA_LLM_STATUS_SUCCESS) {
        if (status == ailia_llm_dart.AILIA_LLM_STATUS_CONTEXT_FULL) {
          _contextFull = true;
          return;
        }
        throw Exception("ailiaLLMSetPrompt returned an error status $status");
      }
    } finally {
      // free string
      for (var i = 0; i < messages.length; i++) {
        final p = messagesPtr[i];
        if (p.content != nullptr) {
          malloc.free(p.content);
        }
        if (p.role != nullptr) {
          malloc.free(p.role);
        }
      }
      malloc.free(messagesPtr);
    }
  }

  /// Advances generation and returns the newly decoded text fragment.
  ///
  /// Call after [setPrompt] or [setPromptJson] and repeat until null is returned.
  /// Returns an empty string when no complete UTF-8 text is available yet;
  /// incomplete multibyte characters are buffered for later calls.
  /// Returns null when generation finishes or the context is full; inspect
  /// [contextFull] to distinguish context overflow.
  /// Throws if the model is unopened or generation fails for another reason.
  String? generate() {
    if (pLLm == nullptr) {
      throw Exception("ailia LLM not initialized.");
    }

    Pointer<Uint32> done = malloc<Uint32>();
    var status = dllHandle.ailiaLLMGenerate(
      pLLm.value,
      done,
    );
    int doneFlag = done.value;
    malloc.free(done);

    _contextFull = false;

    if (doneFlag == 1) {
      return null;
    }

    if (status != ailia_llm_dart.AILIA_LLM_STATUS_SUCCESS) {
      if (status == ailia_llm_dart.AILIA_LLM_STATUS_CONTEXT_FULL) {
        _contextFull = true;
        return null;
      }
      throw Exception("ailiaLLMGenerate returned an error status $status");
    }

    // Try first with gBuff which is a buffer associated to this
    // prompt instance.
    final Pointer<UnsignedInt> size = malloc<UnsignedInt>();
    dllHandle.ailiaLLMGetDeltaTextSize(pLLm.value, size);

    final Pointer<Char> byteBuffer = malloc<Char>(size.value);
    dllHandle.ailiaLLMGetDeltaText(pLLm.value, byteBuffer, size.value);

    var buffer = Uint8List(size.value - 1);
    for (var i = 0; i < size.value - 1; i++) {
      buffer[i] = byteBuffer.elementAt(i).value;
    }

    Uint8List combinedUint8List = Uint8List(_buf.length + buffer.length);
    combinedUint8List.setRange(0, _buf.length, _buf);
    combinedUint8List.setRange(
        _buf.length, _buf.length + buffer.length, buffer);
    _buf = combinedUint8List;

    malloc.free(size);
    malloc.free(byteBuffer);

    String deltaText = "";
    try {
      String text = utf8.decode(_buf);
      if (_beforeText.length != text.length) {
        deltaText = text.substring(_beforeText.length);
      }
      _beforeText = text;
    } on FormatException catch (e) {
      // unicode decode error
    }

    return deltaText;
  }

  /// Returns whether the latest prompt submission or generation hit its context
  /// limit. Initially false; prompt submission and generation update this flag.
  bool contextFull() {
    return _contextFull;
  }

  /// Returns the number of tokens in [text] using the opened model's tokenizer.
  /// Call after [open]; throws if the model is unopened.
  int getTokenCount(String text) {
    if (pLLm == nullptr) {
      throw Exception("ailia LLM not initialized.");
    }

    final Pointer<UnsignedInt> count = malloc<UnsignedInt>();
    Pointer<Char> pText = text.toNativeUtf8().cast<Char>();
    dllHandle.ailiaLLMGetTokenCount(pLLm.value, count, pText);
    int retCount = count.value;
    malloc.free(count);
    return retCount;
  }

  /// Opens a matching vision/audio projector after [open]. Accepts a GGUF
  /// projector or a self-contained, SoC-specific QNN projector package.
  /// [mmprojPath] is the projector file path. Load it before submitting media
  /// with [setPrompt] or [setPromptJson].
  /// Throws if the model is unopened or projector loading fails.
  void openMultimodalProjectorFile(String mmprojPath) {
    if (pLLm == nullptr) {
      throw Exception("ailia LLM not initialized.");
    }

    int status;
    if (Platform.isWindows) {
      Pointer<WChar> path = mmprojPath.toNativeUtf16().cast<WChar>();
      status =
          dllHandle.ailiaLLMOpenMultimodalProjectorFileW(pLLm.value, path);
      malloc.free(path);
    } else {
      Pointer<Char> path = mmprojPath.toNativeUtf8().cast<Char>();
      status =
          dllHandle.ailiaLLMOpenMultimodalProjectorFileA(pLLm.value, path);
      malloc.free(path);
    }
    if (status != ailia_llm_dart.AILIA_LLM_STATUS_SUCCESS) {
      throw Exception(
          "ailiaLLMOpenMultimodalProjectorFile returned an error status $status");
    }
    _multimodalProjectorOpened = true;
  }

  /// Returns `vision` and `audio` support flags for the opened projector.
  /// Call after [openMultimodalProjectorFile] to discover supported media types.
  /// Throws if the model is unopened or the native capability query fails.
  Map<String, bool> getMultimodalCapabilities() {
    if (pLLm == nullptr) {
      throw Exception("ailia LLM not initialized.");
    }

    final Pointer<UnsignedInt> visionSupport = malloc<UnsignedInt>();
    final Pointer<UnsignedInt> audioSupport = malloc<UnsignedInt>();

    int status = dllHandle.ailiaLLMGetMultimodalCapabilities(
        pLLm.value, visionSupport, audioSupport);

    bool vision = visionSupport.value != 0;
    bool audio = audioSupport.value != 0;

    malloc.free(visionSupport);
    malloc.free(audioSupport);

    if (status != ailia_llm_dart.AILIA_LLM_STATUS_SUCCESS) {
      throw Exception(
          "ailiaLLMGetMultimodalCapabilities returned an error status $status");
    }

    return {"vision": vision, "audio": audio};
  }

  /// Converts [messages] and file or byte attachments to native media messages.
  /// Resets streaming state, records context overflow and frees temporary data.
  /// Throws for invalid message fields, invalid media sources or native errors.
  void _setMultimodalPromptInternal(List<Map<String, dynamic>> messages) {
    // Allocate an array of AILIALLMMultimodalChatMessage and initialize it
    final messagesPtr =
        calloc<ailia_llm_dart.AILIALLMMultimodalChatMessage>(messages.length);

    try {
      for (var i = 0; i < messages.length; i++) {
        if (!messages[i].containsKey("content")) {
          throw Exception("missing 'content' property");
        }
        if (!messages[i].containsKey("role")) {
          throw Exception("missing 'role' property");
        }

        final content = _messageContent(messages[i]);
        final role = messages[i]['role'] as String;
        final p = messagesPtr[i];

        p.content = content.toNativeUtf8().cast<Char>();
        p.role = role.toNativeUtf8().cast<Char>();

        // Handle media data if present
        if (messages[i].containsKey('media_data') &&
            messages[i]['media_data'] != null) {
          final mediaList =
              messages[i]['media_data'] as List<Map<String, dynamic>>;
          if (mediaList.isNotEmpty) {
            final mediaPtr =
                calloc<ailia_llm_dart.AILIALLMMediaData>(mediaList.length);
            p.media_data = mediaPtr;
            p.media_count = mediaList.length;

            for (var j = 0; j < mediaList.length; j++) {
              final media = mediaList[j];
              final mediaData = mediaPtr[j];

              mediaData.media_type =
                  (media['media_type'] as String).toNativeUtf8().cast<Char>();
              final filePath = media['file_path'];
              final data = media['data'];
              if ((filePath is String && filePath.isNotEmpty) ==
                  (data != null)) {
                throw ArgumentError(
                    'Exactly one of file_path or data is required for media_data');
              }
              mediaData.file_path = filePath is String
                  ? filePath.toNativeUtf8().cast<Char>()
                  : nullptr;
              if (data != null) {
                final bytes = data is Uint8List
                    ? data
                    : Uint8List.fromList((data as List).cast<int>());
                if (bytes.isEmpty) {
                  throw ArgumentError('Media data buffer must not be empty');
                }
                mediaData.data = malloc<UnsignedChar>(bytes.length);
                mediaData.data
                    .cast<Uint8>()
                    .asTypedList(bytes.length)
                    .setAll(0, bytes);
                mediaData.data_size = bytes.length;
              } else {
                mediaData.data = nullptr;
                mediaData.data_size = 0;
              }
              mediaData.width = media['width'] ?? 0;
              mediaData.height = media['height'] ?? 0;
            }
          } else {
            p.media_data = nullptr;
            p.media_count = 0;
          }
        } else {
          p.media_data = nullptr;
          p.media_count = 0;
        }
      }

      _contextFull = false;
      _buf = Uint8List(0);
      _beforeText = "";

      int status = dllHandle.ailiaLLMSetMultimodalPrompt(
          pLLm.value, messagesPtr, messages.length);
      if (status != ailia_llm_dart.AILIA_LLM_STATUS_SUCCESS) {
        if (status == ailia_llm_dart.AILIA_LLM_STATUS_CONTEXT_FULL) {
          _contextFull = true;
          return;
        }
        throw Exception(
            "ailiaLLMSetMultimodalPrompt returned an error status $status");
      }
    } finally {
      // free strings and media data
      for (var i = 0; i < messages.length; i++) {
        final p = messagesPtr[i];
        if (p.content != nullptr) {
          malloc.free(p.content);
        }
        if (p.role != nullptr) {
          malloc.free(p.role);
        }
        if (p.media_data != nullptr) {
          for (var j = 0; j < p.media_count; j++) {
            final mediaData = p.media_data[j];
            if (mediaData.media_type != nullptr) {
              malloc.free(mediaData.media_type);
            }
            if (mediaData.file_path != nullptr) {
              malloc.free(mediaData.file_path);
            }
            if (mediaData.data != nullptr) {
              malloc.free(mediaData.data);
            }
          }
          malloc.free(p.media_data);
        }
      }
      malloc.free(messagesPtr);
    }
  }
}
