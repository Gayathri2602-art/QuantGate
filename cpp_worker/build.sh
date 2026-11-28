#!/usr/bin/env bash
set -e

mkdir -p onnxruntime/include onnxruntime/lib

# 1. Copy installed libonnxruntime.so from Python's onnxruntime package
ORT_CAPI_DIR=$(python3 -c "import os, onnxruntime; print(os.path.join(os.path.dirname(onnxruntime.__file__), 'capi'))")
cp -f "$ORT_CAPI_DIR"/libonnxruntime*.so* onnxruntime/lib/

# 2. Download matching C++ headers from Microsoft NuGet
curl -fsSL "https://www.nuget.org/api/v2/package/Microsoft.ML.OnnxRuntime/1.22.1" -o ort_nuget.zip
unzip -o -q -j ort_nuget.zip "build/native/include/*.h" -d onnxruntime/include/
rm -f ort_nuget.zip

# 3. Create both runtime SONAME (.so.1) and compile-time linker (.so) symlinks
cd onnxruntime/lib
ln -sf libonnxruntime.so.*.* libonnxruntime.so.1
ln -sf libonnxruntime.so.1 libonnxruntime.so
cd ../..

# 4. Compile & run
g++ -O3 -std=c++17 quantgate_worker.cpp \
    -I onnxruntime/include \
    -L onnxruntime/lib -lonnxruntime \
    -Wl,-rpath,'$ORIGIN/onnxruntime/lib' \
    -o quantgate_worker

echo "Build succeeded! Run ./quantgate_worker to benchmark."
