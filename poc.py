#!/usr/bin/env python3
"""
VecGrep POC - GPU-accelerated semantic similarity grep
Tests: model loading, GPU acceleration, basic similarity matching
"""

import sys
import time
import torch
from sentence_transformers import SentenceTransformer

def main():
    # Check GPU availability
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA device: {torch.cuda.get_device_name(0)}")
        print(f"CUDA version: {torch.version.cuda}")
        device = "cuda"
    else:
        print("WARNING: CUDA not available, falling back to CPU")
        device = "cpu"

    # Load model
    print("\nLoading model: BAAI/bge-small-en-v1.5...")
    start = time.perf_counter()
    model = SentenceTransformer("BAAI/bge-small-en-v1.5", device=device)
    load_time = time.perf_counter() - start
    print(f"Model loaded in {load_time:.2f}s")

    # Test query
    query = "database connection timeout"

    # Sample log lines to search
    lines = [
        "Connection to database timed out after 30 seconds",
        "User authentication successful for admin",
        "Failed to establish connection: timeout exceeded",
        "Memory usage at 85%",
        "Database pool exhausted, connection wait timeout",
        "HTTP request completed in 120ms",
        "Socket timeout while connecting to mysql server",
        "Cache hit ratio: 94.2%",
        "Connection refused by remote host",
        "Query executed successfully in 45ms",
    ]

    print(f"\nQuery: '{query}'")
    print("-" * 60)

    # Encode query and lines
    start = time.perf_counter()
    query_embedding = model.encode(query, convert_to_tensor=True)
    line_embeddings = model.encode(lines, convert_to_tensor=True)
    encode_time = time.perf_counter() - start
    print(f"Encoding time: {encode_time:.4f}s ({len(lines)} lines + query)")

    # Compute similarities
    start = time.perf_counter()
    similarities = torch.nn.functional.cosine_similarity(
        query_embedding.unsqueeze(0), line_embeddings
    )
    sim_time = time.perf_counter() - start
    print(f"Similarity computation: {sim_time:.6f}s")

    # Sort and display results
    print(f"\nResults (threshold: 0.6):")
    print("-" * 60)

    scored = list(zip(similarities.tolist(), lines))
    scored.sort(reverse=True)

    for score, line in scored:
        if score >= 0.6:
            print(f"{score:.3f}  {line}")

    print("\nAll scores:")
    for score, line in scored:
        marker = "✓" if score >= 0.6 else " "
        print(f"{marker} {score:.3f}  {line[:50]}...")

if __name__ == "__main__":
    main()
