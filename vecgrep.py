#!/usr/bin/env python3
"""
VecGrep - GPU-accelerated semantic similarity grep using ONNX Runtime
Find semantically similar lines/chunks in logs, code, and documents.
"""

import argparse
import sys
import time
from pathlib import Path
from typing import Iterator, List, Tuple, Optional
from dataclasses import dataclass, field

import numpy as np

# Default settings
DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_THRESHOLD = 0.6
DEFAULT_CHUNK_SIZE = 256
DEFAULT_OVERLAP = 64
CACHE_DIR = Path.home() / ".cache" / "vecgrep"

# BGE models require instruction prefix for queries (not documents)
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class DebugStats:
    """Track and display processing statistics."""

    def __init__(self, chunk_mode: str):
        self.start_time = time.perf_counter()
        self.total_processed = 0
        self.chunk_mode = chunk_mode
        self._last_update = 0
        self._initialized = False
        # Profiling accumulators
        self.tokenize_time = 0.0
        self.inference_time = 0.0
        self.pooling_time = 0.0
        self.similarity_time = 0.0
        self.batch_count = 0

    def update(self, count: int):
        """Update processed count and refresh display."""
        self.total_processed += count
        now = time.perf_counter()
        # Initialize display on first update
        if not self._initialized:
            self._init_display()
            self._initialized = True
        # Throttle updates to avoid excessive output
        if now - self._last_update >= 0.1:
            self._display()
            self._last_update = now

    def add_profile(self, tokenize: float, inference: float, pooling: float, similarity: float = 0.0):
        """Add timing from one batch."""
        self.tokenize_time += tokenize
        self.inference_time += inference
        self.pooling_time += pooling
        self.similarity_time += similarity
        self.batch_count += 1

    def _display(self):
        """Display stats on two lines at cursor position."""
        elapsed = time.perf_counter() - self.start_time
        rate = self.total_processed / elapsed if elapsed > 0 else 0
        unit = "lines" if self.chunk_mode == "line" else "chunks"

        # Build profile line
        total_profiled = self.tokenize_time + self.inference_time + self.pooling_time + self.similarity_time
        if total_profiled > 0:
            tok_pct = 100 * self.tokenize_time / total_profiled
            inf_pct = 100 * self.inference_time / total_profiled
            pool_pct = 100 * self.pooling_time / total_profiled
            profile_line = f"[profile] tok:{tok_pct:4.1f}% inf:{inf_pct:4.1f}% pool:{pool_pct:4.1f}%"
        else:
            profile_line = "[profile] waiting..."

        # Move up one line, clear both lines, write both
        sys.stderr.write(f"\033[2A\033[K[debug] {self.total_processed} {unit} | {rate:.1f} {unit}/sec | {elapsed:.1f}s\n\033[K{profile_line}\n")
        sys.stderr.flush()

    def _init_display(self):
        """Initialize display with blank lines."""
        sys.stderr.write("\n\n")
        sys.stderr.flush()

    def finish(self):
        """Final stats display with profiling breakdown."""
        elapsed = time.perf_counter() - self.start_time
        rate = self.total_processed / elapsed if elapsed > 0 else 0
        unit = "lines" if self.chunk_mode == "line" else "chunks"

        # Final summary
        total_profiled = self.tokenize_time + self.inference_time + self.pooling_time + self.similarity_time

        # Clear the live display (only if it was initialized)
        if self._initialized:
            sys.stderr.write(f"\033[2A\033[K[debug] {self.total_processed} {unit} | {rate:.1f} {unit}/sec | {elapsed:.1f}s\n\033[K")
        else:
            sys.stderr.write(f"[debug] {self.total_processed} {unit} | {rate:.1f} {unit}/sec | {elapsed:.1f}s\n")

        if total_profiled > 0:
            sys.stderr.write(f"\n[profile] {self.batch_count} batches:\n")
            sys.stderr.write(f"  tokenize:   {self.tokenize_time:6.2f}s ({100*self.tokenize_time/total_profiled:5.1f}%)\n")
            sys.stderr.write(f"  inference:  {self.inference_time:6.2f}s ({100*self.inference_time/total_profiled:5.1f}%)\n")
            sys.stderr.write(f"  pooling:    {self.pooling_time:6.2f}s ({100*self.pooling_time/total_profiled:5.1f}%)\n")
            sys.stderr.write(f"  similarity: {self.similarity_time:6.2f}s ({100*self.similarity_time/total_profiled:5.1f}%)\n")
        sys.stderr.flush()


@dataclass
class Match:
    """A matching chunk/line with metadata."""
    text: str
    score: float
    source: str  # filename or "stdin"
    line_num: int
    context_before: List[str] = field(default_factory=list)
    context_after: List[str] = field(default_factory=list)


class OnnxEmbedder:
    """ONNX-based text embedder with GPU acceleration."""

    def __init__(self, model_dir: Path, use_gpu: bool = True):
        import onnxruntime as ort
        from transformers import AutoTokenizer

        self.model_dir = model_dir
        onnx_path = model_dir / "onnx" / "model.onnx"

        if not onnx_path.exists():
            raise FileNotFoundError(f"ONNX model not found at {onnx_path}")

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir))

        # Setup ONNX session
        providers = ort.get_available_providers()
        if use_gpu and "CUDAExecutionProvider" in providers:
            session_providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            self.device = "cuda"
        else:
            session_providers = ["CPUExecutionProvider"]
            self.device = "cpu"

        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.session = ort.InferenceSession(
            str(onnx_path),
            sess_options,
            providers=session_providers
        )

        # Check actual provider
        active = self.session.get_providers()
        if "CUDAExecutionProvider" in active:
            self.device = "cuda"
        else:
            self.device = "cpu"

        # Get input names for the model
        self.input_names = [inp.name for inp in self.session.get_inputs()]

    def encode(self, texts: List[str], is_query: bool = False, debug_stats: Optional['DebugStats'] = None) -> np.ndarray:
        """Encode texts to normalized embeddings."""
        if not texts:
            return np.array([])

        if is_query:
            texts = [BGE_QUERY_PREFIX + t for t in texts]

        # --- Tokenization ---
        t0 = time.perf_counter()
        inputs = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="np"
        )

        ort_inputs = {
            "input_ids": inputs["input_ids"].astype(np.int64),
            "attention_mask": inputs["attention_mask"].astype(np.int64),
        }

        # Add token_type_ids if model expects it
        if "token_type_ids" in self.input_names:
            ort_inputs["token_type_ids"] = inputs.get(
                "token_type_ids",
                np.zeros_like(inputs["input_ids"])
            ).astype(np.int64)
        t1 = time.perf_counter()

        # --- Inference ---
        outputs = self.session.run(None, ort_inputs)
        t2 = time.perf_counter()

        # outputs[0] is last_hidden_state: [batch, seq_len, hidden_dim]
        token_embeddings = outputs[0]

        # --- Pooling ---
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
        t3 = time.perf_counter()

        # Record timing if profiling
        if debug_stats:
            debug_stats.add_profile(
                tokenize=t1 - t0,
                inference=t2 - t1,
                pooling=t3 - t2,
            )

        return embeddings


def get_cache_path(model_name: str) -> Path:
    """Get the cache path for a model."""
    safe_name = model_name.replace("/", "_")
    return CACHE_DIR / safe_name


def download_model(model_name: str, cache_dir: Path) -> Path:
    """Download model from HuggingFace (with mirror fallback) and export to ONNX."""
    from huggingface_hub import snapshot_download
    from transformers import AutoModel, AutoTokenizer
    import torch

    local_dir = cache_dir / model_name.replace("/", "_")
    onnx_dir = local_dir / "onnx"

    # Download model files
    if not local_dir.exists() or not (local_dir / "config.json").exists():
        print(f"Downloading {model_name}...", file=sys.stderr)
        try:
            snapshot_download(
                repo_id=model_name,
                local_dir=str(local_dir),
                ignore_patterns=["*.onnx", "*.onnx_data"],  # We'll create our own ONNX
            )
        except Exception as e:
            print(f"HuggingFace download failed: {e}", file=sys.stderr)
            print("Trying hf-mirror.com fallback...", file=sys.stderr)
            snapshot_download(
                repo_id=model_name,
                local_dir=str(local_dir),
                endpoint="https://hf-mirror.com",
                ignore_patterns=["*.onnx", "*.onnx_data"],
            )

    # Export to ONNX if not already done
    onnx_path = onnx_dir / "model.onnx"
    if not onnx_path.exists():
        print("Exporting to ONNX format...", file=sys.stderr)
        onnx_dir.mkdir(parents=True, exist_ok=True)

        model = AutoModel.from_pretrained(str(local_dir))
        tokenizer = AutoTokenizer.from_pretrained(str(local_dir))

        model.eval()

        # Create dummy input
        dummy_input = tokenizer(
            "dummy text for export",
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512
        )

        # Export
        torch.onnx.export(
            model,
            (dummy_input["input_ids"], dummy_input["attention_mask"]),
            str(onnx_path),
            input_names=["input_ids", "attention_mask"],
            output_names=["last_hidden_state"],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "sequence"},
                "attention_mask": {0: "batch", 1: "sequence"},
                "last_hidden_state": {0: "batch", 1: "sequence"},
            },
            opset_version=14,
        )
        print("ONNX export complete", file=sys.stderr)

    return local_dir


def load_embedder(model_name: str = DEFAULT_MODEL, use_gpu: bool = True) -> OnnxEmbedder:
    """Load ONNX embedder, downloading model if needed."""
    cache_path = get_cache_path(model_name)
    onnx_path = cache_path / "onnx" / "model.onnx"

    # Download and export if needed
    if not onnx_path.exists():
        download_model(model_name, CACHE_DIR)

    return OnnxEmbedder(cache_path, use_gpu=use_gpu)


def read_lines_from_file(filepath: Path) -> Iterator[Tuple[int, str]]:
    """Read lines from a file, yielding (line_number, line)."""
    try:
        with open(filepath, "r", encoding="utf-8", errors="replace") as f:
            for i, line in enumerate(f, 1):
                yield i, line.rstrip("\n\r")
    except (IOError, OSError) as e:
        print(f"Error reading {filepath}: {e}", file=sys.stderr)


def read_lines_from_stdin() -> Iterator[Tuple[int, str]]:
    """Read lines from stdin, yielding (line_number, line)."""
    for i, line in enumerate(sys.stdin, 1):
        yield i, line.rstrip("\n\r")


def chunk_by_lines(lines: List[Tuple[int, str]]) -> Iterator[Tuple[int, str, int, int]]:
    """Chunk by lines. Yields (line_num, text, start_line, end_line)."""
    for line_num, text in lines:
        if text.strip():  # Skip empty lines
            yield line_num, text, line_num, line_num


def chunk_by_paragraph(lines: List[Tuple[int, str]]) -> Iterator[Tuple[int, str, int, int]]:
    """Chunk by paragraphs (separated by blank lines)."""
    paragraph = []
    start_line = None

    for line_num, text in lines:
        if text.strip():
            if start_line is None:
                start_line = line_num
            paragraph.append(text)
        elif paragraph:
            yield start_line, "\n".join(paragraph), start_line, line_num - 1
            paragraph = []
            start_line = None

    if paragraph:
        yield start_line, "\n".join(paragraph), start_line, lines[-1][0] if lines else start_line


def chunk_by_size(lines: List[Tuple[int, str]], chunk_size: int, overlap: int) -> Iterator[Tuple[int, str, int, int]]:
    """Chunk by token count with sliding window overlap."""
    full_text = []
    line_starts = []  # Track where each line starts in full_text

    current_pos = 0
    for line_num, text in lines:
        line_starts.append((current_pos, line_num))
        full_text.append(text)
        current_pos += len(text) + 1  # +1 for newline

    joined = "\n".join(full_text)
    words = joined.split()

    if not words:
        return

    step = max(1, chunk_size - overlap)

    for i in range(0, len(words), step):
        chunk_words = words[i:i + chunk_size]
        chunk_text = " ".join(chunk_words)

        # Approximate line number (simplified)
        char_pos = len(" ".join(words[:i])) if i > 0 else 0
        line_num = 1
        for pos, ln in line_starts:
            if pos <= char_pos:
                line_num = ln
            else:
                break

        yield line_num, chunk_text, line_num, line_num


def get_context(all_lines: List[Tuple[int, str]], target_line: int, context_size: int) -> Tuple[List[str], List[str]]:
    """Get context lines before and after a target line."""
    line_map = {ln: text for ln, text in all_lines}

    before = []
    for i in range(target_line - context_size, target_line):
        if i in line_map:
            before.append(f"{i}: {line_map[i]}")

    after = []
    for i in range(target_line + 1, target_line + context_size + 1):
        if i in line_map:
            after.append(f"{i}: {line_map[i]}")

    return before, after


def process_input(
    source: str,
    lines: List[Tuple[int, str]],
    embedder: OnnxEmbedder,
    query_embedding: np.ndarray,
    threshold: float,
    chunk_mode: str,
    chunk_size: int,
    overlap: int,
    context_lines: int,
    batch_size: int = 64,
    debug_stats: Optional[DebugStats] = None,
) -> Iterator[Match]:
    """Process input and yield matches above threshold."""

    # Select chunking strategy
    if chunk_mode == "paragraph":
        chunks = list(chunk_by_paragraph(lines))
    elif chunk_mode == "fixed":
        chunks = list(chunk_by_size(lines, chunk_size, overlap))
    else:  # line mode (default)
        chunks = list(chunk_by_lines(lines))

    if not chunks:
        return

    # Process in batches for efficiency
    for batch_start in range(0, len(chunks), batch_size):
        batch = chunks[batch_start:batch_start + batch_size]
        texts = [text for _, text, _, _ in batch]

        # Encode batch (documents, not queries)
        embeddings = embedder.encode(texts, is_query=False, debug_stats=debug_stats)

        # Compute similarities
        t_sim_start = time.perf_counter()
        similarities = np.dot(embeddings, query_embedding.T).flatten()
        t_sim_end = time.perf_counter()

        # Update debug stats
        if debug_stats:
            debug_stats.similarity_time += t_sim_end - t_sim_start
            debug_stats.update(len(batch))

        # Yield matches above threshold
        for i, (line_num, text, start_line, end_line) in enumerate(batch):
            score = similarities[i]
            if score >= threshold:
                ctx_before, ctx_after = [], []
                if context_lines > 0:
                    ctx_before, ctx_after = get_context(lines, line_num, context_lines)

                yield Match(
                    text=text,
                    score=score,
                    source=source,
                    line_num=line_num,
                    context_before=ctx_before,
                    context_after=ctx_after,
                )


def format_output(match: Match, show_scores: bool, source_prefix: bool) -> str:
    """Format a match for output."""
    parts = []

    if show_scores:
        parts.append(f"{match.score:.3f}")

    if source_prefix:
        parts.append(f"{match.source}:{match.line_num}:")

    parts.append(match.text)

    if show_scores:
        return "  ".join(parts)
    elif len(parts) > 1:
        return " ".join(parts[:-1]) + " " + parts[-1]
    else:
        return parts[0]


def collect_files(paths: List[str], recursive: bool) -> Iterator[Path]:
    """Collect files from paths, handling directories if recursive."""
    for path_str in paths:
        path = Path(path_str)

        if path.is_file():
            yield path
        elif path.is_dir():
            if recursive:
                for file_path in path.rglob("*"):
                    if file_path.is_file():
                        yield file_path
            else:
                print(f"Warning: {path} is a directory, use -r to recurse", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(
        description="VecGrep - Semantic similarity grep (ONNX Runtime)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  cat server.log | vecgrep "connection refused"
  vecgrep "memory leak" app.log
  vecgrep -r "auth failure" ./logs/
  vecgrep -t 0.75 "payment error" tx.log
  vecgrep -s "null pointer" debug.log
  vecgrep -C 3 "stack overflow" crash.log
        """
    )

    parser.add_argument("query", help="Semantic search query")
    parser.add_argument("files", nargs="*", help="Files or directories to search")

    parser.add_argument("-t", "--threshold", type=float, default=DEFAULT_THRESHOLD,
                        help=f"Similarity threshold (default: {DEFAULT_THRESHOLD})")
    parser.add_argument("-s", "--scores", action="store_true",
                        help="Show similarity scores")
    parser.add_argument("-r", "--recursive", action="store_true",
                        help="Recursively search directories")
    parser.add_argument("-C", "--context", type=int, default=0,
                        help="Lines of context to show")

    # Chunking options
    chunk_group = parser.add_mutually_exclusive_group()
    chunk_group.add_argument("--line", action="store_true", default=True,
                             help="Line-by-line mode (default)")
    chunk_group.add_argument("--paragraph", action="store_true",
                             help="Paragraph mode")
    chunk_group.add_argument("--chunk-size", type=int,
                             help="Fixed chunk size in tokens")
    parser.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP,
                        help=f"Overlap for fixed chunks (default: {DEFAULT_OVERLAP})")

    # Advanced options
    parser.add_argument("--model", default=DEFAULT_MODEL,
                        help=f"Model to use (default: {DEFAULT_MODEL})")
    parser.add_argument("--cpu", action="store_true",
                        help="Force CPU mode")
    parser.add_argument("--batch-size", type=int, default=64,
                        help="Batch size for encoding (default: 64)")
    parser.add_argument("--debug", action="store_true",
                        help="Show live processing speed stats")

    args = parser.parse_args()

    # Check ONNX Runtime
    try:
        import onnxruntime as ort
        providers = ort.get_available_providers()
        has_cuda = "CUDAExecutionProvider" in providers
    except ImportError:
        print("ERROR: onnxruntime not installed", file=sys.stderr)
        sys.exit(1)

    # Print runtime status
    print(f"ONNX Runtime", file=sys.stderr, end="")
    if has_cuda and not args.cpu:
        print(" | CUDA GPU acceleration", file=sys.stderr)
    else:
        print(" | CPU only", file=sys.stderr)

    # Determine device
    use_gpu = not args.cpu and has_cuda

    # Load embedder
    print(f"Loading model...", file=sys.stderr, end=" ", flush=True)
    try:
        embedder = load_embedder(args.model, use_gpu=use_gpu)
        print(f"done ({embedder.device})", file=sys.stderr)
    except Exception as e:
        print(f"\nERROR: Failed to load model: {e}", file=sys.stderr)
        sys.exit(1)

    # Encode query
    query_embedding = embedder.encode([args.query], is_query=True)[0]

    # Determine chunk mode
    if args.chunk_size:
        chunk_mode = "fixed"
    elif args.paragraph:
        chunk_mode = "paragraph"
    else:
        chunk_mode = "line"

    chunk_size = args.chunk_size or DEFAULT_CHUNK_SIZE

    # Process inputs
    has_files = bool(args.files)
    source_prefix = has_files  # Show source prefix when processing files

    # Initialize debug stats if requested
    debug_stats = DebugStats(chunk_mode) if args.debug else None

    def process_source(source_name: str, lines: List[Tuple[int, str]]):
        """Process a single source and print matches."""
        matches = process_input(
            source=source_name,
            lines=lines,
            embedder=embedder,
            query_embedding=query_embedding,
            threshold=args.threshold,
            chunk_mode=chunk_mode,
            chunk_size=chunk_size,
            overlap=args.overlap,
            context_lines=args.context,
            batch_size=args.batch_size,
            debug_stats=debug_stats,
        )

        for match in matches:
            # Print context before
            if match.context_before:
                for ctx_line in match.context_before:
                    print(f"  {ctx_line}")

            # Print match
            output = format_output(match, args.scores, source_prefix)
            print(output)

            # Print context after
            if match.context_after:
                for ctx_line in match.context_after:
                    print(f"  {ctx_line}")

            if match.context_before or match.context_after:
                print("--")  # Separator between context groups

    if has_files:
        # Process files
        for filepath in collect_files(args.files, args.recursive):
            lines = list(read_lines_from_file(filepath))
            process_source(str(filepath), lines)
    else:
        # Process stdin
        if sys.stdin.isatty():
            print("Reading from stdin (Ctrl+D to end)...", file=sys.stderr)
        lines = list(read_lines_from_stdin())
        process_source("stdin", lines)

    # Finish debug stats
    if debug_stats:
        debug_stats.finish()


if __name__ == "__main__":
    main()
