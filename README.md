# QuantGate: Hybrid Edge-Cloud Semantic Inference Gateway

**QuantGate** is an end-to-end Edge AI and System Design project that combines **Qualcomm AI Hub W8A8 (INT8) quantization**, a **low-latency C++17 ONNX Runtime profiler**, and a **Python FastAPI multi-tier inference gateway**.

It minimizes inference latency and cloud compute costs by serving high-confidence requests at the edge, absorbing repeated/similar traffic via L1/L2 caching, and routing only low-confidence edge cases to a heavier cloud tier.

---

## Repository Structure

```text
QuantGate/
├── colab/
│   └── QuantGate_Colab.ipynb       # End-to-end Google Colab notebook
├── cpp_worker/
│   ├── quantgate_worker.cpp        # C++17 ONNX Runtime P50/P95/P99 profiler
│   └── build.sh                    # g++ compilation script
├── gateway/
│   ├── app.py                      # FastAPI multi-tier inference gateway
│   └── load_test.py                # 100-request benchmark & SQLite telemetry
├── docs/
│   └── quantgate_project_guide.pdf # Full architecture & interview guide
├── screenshots/
│   ├── qai_hub_jobs.png            # Qualcomm AI Hub compile/profile jobs
│   ├── cpp_benchmark.png           # C++ FP32 vs W8A8 INT8 latency output
│   └── gateway_telemetry.png       # FastAPI 100-request routing telemetry
├── .gitignore
├── README.md
└── requirements.txt
```

---

## Architecture & Request Flow

Every incoming request to `POST /infer` passes through a 4-tier routing pipeline protected by a **Token-Bucket Rate Limiter** and logged to **SQLite**:

1. **Tier 1 — L1 Exact Cache (LRU):** $O(1)$ SHA-256 hash lookup for identical requests.
2. **Tier 2 — L2 Semantic Cache (Vector Similarity):** Cosine similarity ($\ge 0.95$) against normalized embeddings to catch near-duplicate queries.
3. **Tier 3 — Qualcomm Edge INT8 Inference:** Executes the quantized `mobilenet_v3_large` W8A8 ONNX model locally via ONNX Runtime.
4. **Tier 4 — Confidence-Based Cloud Fallback:** Routes predictions with confidence $< 0.70$ to a fallback cloud tier.

---

## Tech Stack

| Layer | Technologies | Purpose |
|---|---|---|
| **Model & Quantization** | Qualcomm AI Hub (`qai-hub-models`), `mobilenet_v3_large` (FP32 & W8A8 INT8) | Export, quantize, compile, and profile models targeting Snapdragon (`Samsung Galaxy S25`) |
| **Low-Level Profiling** | C++17, ONNX Runtime C++ API, `g++ -O3` | Bare-metal P50 / P95 / P99 tail-latency benchmarking without Python GIL overhead |
| **System Design Gateway** | Python, FastAPI, Pydantic, NumPy, SQLite | Rate limiting, L1/L2 caching, confidence routing, and request telemetry |

---

## Why Hybrid C++ and Python?

- **C++17 (`cpp_worker/quantgate_worker.cpp`)** handles the core inference profiler to eliminate Python's Global Interpreter Lock (GIL) and garbage collection jitter, enabling accurate microsecond-level tail-latency measurements (P50/P95/P99) with dynamic `uint8` / `float32` tensor binding.
- **Python (`gateway/app.py`)** handles the orchestration and system design layer (FastAPI, Token-Bucket rate limiting, LRU & cosine-similarity caching, and SQLite telemetry) for rapid iteration and clean API design.

---

## Results & Screenshots

### 1. Qualcomm AI Hub Quantization & Profiling
![Qualcomm AI Hub Jobs](screenshots/qai_hub_jobs.png)

### 2. C++17 ONNX Runtime Benchmark (FP32 vs. W8A8 INT8)
![C++ Benchmark Output](screenshots/cpp_benchmark.png)

### 3. FastAPI Gateway 100-Request Load Test Telemetry
![Gateway Telemetry](screenshots/gateway_telemetry.png)

---

## Key Engineering Challenges Solved

- **Dynamic Input Tensor Typing (`uint8` vs. `float32`):** Qualcomm's W8A8 quantized ONNX model expects raw `uint8` (`0–255`) inputs, while the FP32 baseline expects `float32`. Both the C++ worker and Python gateway dynamically inspect the ONNX graph's input metadata before allocating tensors.
- **Linux Dynamic Linker (`SONAME`) Resolution:** Resolved `libonnxruntime.so.1` runtime loading errors by configuring both `.so` (compile-time) and `.so.1` (runtime `SONAME`) symlinks alongside `-Wl,-rpath,'$ORIGIN/onnxruntime/lib'`.
- **Reliable C++ Header Extraction:** Bypassed GitHub API rate limits in Colab by pairing Python's installed `libonnxruntime.so` with exact-version C++ headers extracted from the official Microsoft NuGet package (`unzip -o`).

---

## How to Run

### Option A: Google Colab (Recommended)
1. Open `colab/QuantGate_Colab.ipynb` in Google Colab.
2. Configure your Qualcomm AI Hub API token:
   ```bash
   qai-hub configure --api_token <YOUR_TOKEN>
   ```
3. Run all cells sequentially to export the FP32 & W8A8 ONNX models, compile/run the C++17 profiler, and execute the 100-request FastAPI load test.

### Option B: Local Setup
```bash
# 1. Install Python dependencies
pip install -r requirements.txt

# 2. Build the C++17 ONNX Runtime profiler
cd cpp_worker && bash build.sh

# 3. Start the FastAPI inference gateway
cd ../gateway && uvicorn app:app --host 0.0.0.0 --port 8000

# 4. Run the 100-request load test
python load_test.py
```

---

## Documentation
For a complete deep dive into the architecture, error-resolution log, and system design trade-offs, see [`docs/quantgate_project_guide.pdf`](docs/quantgate_project_guide.pdf).
