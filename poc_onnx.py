#!/usr/bin/env python3
"""
POC: Test ONNX Runtime with GPU acceleration for BGE embeddings
"""

import numpy as np
import time
from pathlib import Path

print("=== ONNX Runtime POC ===\n")

# Check ONNX Runtime availability and providers
try:
    import onnxruntime as ort
    print(f"ONNX Runtime version: {ort.__version__}")
    print(f"Available providers: {ort.get_available_providers()}")
except ImportError:
    print("ERROR: onnxruntime not installed")
    exit(1)

# Check for GPU provider
providers = ort.get_available_providers()
use_gpu = "CUDAExecutionProvider" in providers

if use_gpu:
    print("\n[OK] CUDA GPU acceleration available!")
    session_providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
else:
    print("\n[!!] No GPU acceleration, using CPU")
    session_providers = ["CPUExecutionProvider"]

# Load model from local cache
MODEL_DIR = Path(r"C:\Users\SDr\.cache\vecgrep\BAAI_bge-small-en-v1.5")
ONNX_PATH = MODEL_DIR / "onnx" / "model.onnx"

print(f"\n=== Loading Model ===")
print(f"ONNX path: {ONNX_PATH}")

if not ONNX_PATH.exists():
    print(f"ERROR: Model not found at {ONNX_PATH}")
    exit(1)

# Load tokenizer
from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
print(f"Tokenizer loaded")

# Create ONNX session with GPU
sess_options = ort.SessionOptions()
sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

session = ort.InferenceSession(
    str(ONNX_PATH),
    sess_options,
    providers=session_providers
)

# Check which provider is actually being used
active_providers = session.get_providers()
print(f"Active providers: {active_providers}")

# Get model input/output info
print("\nModel inputs:")
for inp in session.get_inputs():
    print(f"  {inp.name}: {inp.shape} ({inp.type})")

print("\nModel outputs:")
for out in session.get_outputs():
    print(f"  {out.name}: {out.shape} ({out.type})")

# BGE query prefix
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

def encode_texts(texts, is_query=False):
    """Encode texts to embeddings using ONNX model."""
    if is_query:
        texts = [BGE_QUERY_PREFIX + t for t in texts]

    inputs = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=512,
        return_tensors="np"
    )

    # Run inference
    ort_inputs = {
        "input_ids": inputs["input_ids"].astype(np.int64),
        "attention_mask": inputs["attention_mask"].astype(np.int64),
    }

    # Add token_type_ids if model expects it
    input_names = [inp.name for inp in session.get_inputs()]
    if "token_type_ids" in input_names:
        ort_inputs["token_type_ids"] = inputs.get(
            "token_type_ids",
            np.zeros_like(inputs["input_ids"])
        ).astype(np.int64)

    outputs = session.run(None, ort_inputs)

    # outputs[0] is last_hidden_state: [batch, seq_len, hidden_dim]
    token_embeddings = outputs[0]

    # Mean pooling
    attention_mask = inputs["attention_mask"]
    input_mask_expanded = np.expand_dims(attention_mask, -1)
    input_mask_expanded = np.broadcast_to(input_mask_expanded, token_embeddings.shape)

    sum_embeddings = np.sum(token_embeddings * input_mask_expanded, axis=1)
    sum_mask = np.clip(np.sum(input_mask_expanded, axis=1), a_min=1e-9, a_max=None)

    embeddings = sum_embeddings / sum_mask

    # Normalize
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings = embeddings / norms

    return embeddings

# Test embedding generation
print("\n=== Testing Embedding Generation ===")

test_query = "database connection timeout"
test_documents = [
    "Connection to MySQL server timed out after 30 seconds",
    "ERROR: Failed to establish database connection - timeout exceeded",
    "User logged in successfully",
    "Memory allocation failed: out of heap space",
    "Socket connection refused on port 5432",
    "Database query completed in 0.5ms",
    "Connection pool exhausted, waiting for available connection",
]

# Encode query
print(f"\nQuery: \"{test_query}\"")
start = time.perf_counter()
query_emb = encode_texts([test_query], is_query=True)
query_time = time.perf_counter() - start
print(f"Query encoding time: {query_time*1000:.2f}ms")
print(f"Query embedding shape: {query_emb.shape}")

# Encode documents
start = time.perf_counter()
doc_embs = encode_texts(test_documents, is_query=False)
doc_time = time.perf_counter() - start
print(f"Document encoding time ({len(test_documents)} docs): {doc_time*1000:.2f}ms")

# Compute cosine similarities
similarities = np.dot(doc_embs, query_emb.T).flatten()

print(f"\n=== Results (threshold: 0.6) ===")
for i, (doc, sim) in enumerate(zip(test_documents, similarities)):
    marker = "*" if sim >= 0.6 else " "
    print(f"{marker} {sim:.3f}  {doc[:60]}")

# Benchmark
print("\n=== Benchmark ===")

import random
random.seed(42)
words = ["error", "warning", "info", "debug", "connection", "timeout", "failed",
         "success", "database", "server", "client", "request", "response", "memory",
         "disk", "network", "user", "session", "token", "auth", "permission"]

large_batch = [" ".join(random.choices(words, k=random.randint(5, 15))) for _ in range(100)]

# Warm up
_ = encode_texts(large_batch[:10])

# Benchmark different batch sizes
for batch_size in [10, 50, 100]:
    batch = large_batch[:batch_size]

    start = time.perf_counter()
    for _ in range(3):
        _ = encode_texts(batch)
    elapsed = (time.perf_counter() - start) / 3

    throughput = batch_size / elapsed
    print(f"Batch size {batch_size:3d}: {elapsed*1000:6.1f}ms ({throughput:.0f} texts/sec)")

print("\n=== POC Complete ===")
