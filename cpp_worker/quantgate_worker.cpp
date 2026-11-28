#include <iostream>
#include <vector>
#include <chrono>
#include <algorithm>
#include <numeric>
#include <filesystem>
#include <cstdint>
#include <onnxruntime_cxx_api.h>

namespace fs = std::filesystem;

double percentile(std::vector<double>& v, double p) {
    size_t idx = std::min(static_cast<size_t>(p * v.size()), v.size() - 1);
    return v[idx];
}

std::string find_onnx_file(const std::string& dir) {
    for (const auto& entry : fs::recursive_directory_iterator(dir)) {
        if (entry.path().extension() == ".onnx") return entry.path().string();
    }
    throw std::runtime_error("No .onnx file found in " + dir);
}

void profile_model(const std::string& label, const std::string& model_path, int warmup = 25, int runs = 250) {
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "QuantGateProfiler");
    Ort::SessionOptions opts;
    opts.SetIntraOpNumThreads(2);
    opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

    Ort::Session session(env, model_path.c_str(), opts);
    Ort::AllocatorWithDefaultOptions allocator;

    auto input_name_ptr = session.GetInputNameAllocated(0, allocator);
    auto output_name_ptr = session.GetOutputNameAllocated(0, allocator);
    const char* input_names[] = {input_name_ptr.get()};
    const char* output_names[] = {output_name_ptr.get()};

    // Dynamically inspect expected input shape and element type (float32 vs uint8)
    auto type_info = session.GetInputTypeInfo(0);
    auto tensor_info = type_info.GetTensorTypeAndShapeInfo();
    ONNXTensorElementDataType elem_type = tensor_info.GetElementType();
    std::vector<int64_t> shape = tensor_info.GetShape();
    for (auto& dim : shape) {
        if (dim <= 0) dim = 1;
    }

    size_t num_elements = 1;
    for (int64_t dim : shape) num_elements *= static_cast<size_t>(dim);

    Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::vector<float> float_buf;
    std::vector<uint8_t> uint8_buf;
    Ort::Value input_tensor{nullptr};

    if (elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8) {
        uint8_buf.assign(num_elements, 128);
        input_tensor = Ort::Value::CreateTensor<uint8_t>(
            mem_info, uint8_buf.data(), uint8_buf.size(), shape.data(), shape.size());
    } else {
        float_buf.assign(num_elements, 0.5f);
        input_tensor = Ort::Value::CreateTensor<float>(
            mem_info, float_buf.data(), float_buf.size(), shape.data(), shape.size());
    }

    // Warmup runs to stabilize CPU caches & thread pools
    for (int i = 0; i < warmup; ++i) {
        session.Run(Ort::RunOptions{nullptr}, input_names, &input_tensor, 1, output_names, 1);
    }

    // Tail latency measurement (MLPerf-style P50/P95/P99)
    std::vector<double> latencies;
    latencies.reserve(runs);
    for (int i = 0; i < runs; ++i) {
        auto t0 = std::chrono::high_resolution_clock::now();
        session.Run(Ort::RunOptions{nullptr}, input_names, &input_tensor, 1, output_names, 1);
        auto t1 = std::chrono::high_resolution_clock::now();
        latencies.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }

    std::sort(latencies.begin(), latencies.end());
    double avg = std::accumulate(latencies.begin(), latencies.end(), 0.0) / runs;
    double file_mb = static_cast<double>(fs::file_size(model_path)) / (1024.0 * 1024.0);

    std::cout << "=== " << label << " (" << file_mb << " MB, dtype="
              << (elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8 ? "uint8" : "float32") << ") ===\n"
              << "  Avg: " << avg << " ms | P50: " << percentile(latencies, 0.50)
              << " ms | P95: " << percentile(latencies, 0.95)
              << " ms | P99: " << percentile(latencies, 0.99) << " ms\n\n";
}

int main() {
    profile_model("Qualcomm FP32 Baseline", find_onnx_file("../models/fp32"));
    profile_model("Qualcomm W8A8 INT8",     find_onnx_file("../models/int8"));
    return 0;
}
