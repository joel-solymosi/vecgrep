#!/usr/bin/env python3
"""
VecGrep - GPU-accelerated semantic similarity grep
Find semantically similar lines/chunks in logs, code, and documents.
"""

import argparse
import sys
from pathlib import Path
from typing import Iterator, List, Tuple, Optional
from dataclasses import dataclass

import torch
from sentence_transformers import SentenceTransformer

# Default settings
DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_THRESHOLD = 0.6
DEFAULT_CHUNK_SIZE = 256
DEFAULT_OVERLAP = 64
CACHE_DIR = Path.home() / ".cache" / "vecgrep"

# BGE models require instruction prefix for queries (not documents)
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


@dataclass
class Match:
    """A matching chunk/line with metadata."""
    text: str
    score: float
    source: str  # filename or "stdin"
    line_num: int
    context_before: List[str] = None
    context_after: List[str] = None


def get_cache_path(model_name: str) -> Path:
    """Get the cache path for a model."""
    safe_name = model_name.replace("/", "_")
    return CACHE_DIR / safe_name


def download_from_mirror(model_name: str, cache_dir: Path) -> Path:
    """Download model from hf-mirror.com fallback."""
    from huggingface_hub import snapshot_download

    local_dir = cache_dir / model_name.replace("/", "_")
    local_dir.mkdir(parents=True, exist_ok=True)

    snapshot_download(
        repo_id=model_name,
        local_dir=str(local_dir),
        endpoint="https://hf-mirror.com",
    )
    return local_dir


def load_model(model_name: str = DEFAULT_MODEL, device: str = None) -> SentenceTransformer:
    """Load model with caching and HuggingFace mirror fallback."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    cache_path = get_cache_path(model_name)

    # Try loading from cache first
    if cache_path.exists():
        try:
            return SentenceTransformer(str(cache_path), device=device)
        except Exception:
            pass  # Cache corrupted, re-download

    # Try HuggingFace
    try:
        model = SentenceTransformer(model_name, device=device, cache_folder=str(CACHE_DIR))
        # Save to our cache location for faster future loads
        model.save(str(cache_path))
        return model
    except Exception as e:
        print(f"HuggingFace download failed: {e}", file=sys.stderr)
        print("Trying hf-mirror.com fallback...", file=sys.stderr)

    # Fallback to hf-mirror.com
    try:
        local_path = download_from_mirror(model_name, CACHE_DIR)
        model = SentenceTransformer(str(local_path), device=device)
        return model
    except Exception as e:
        print(f"Mirror download also failed: {e}", file=sys.stderr)
        sys.exit(1)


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
    model: SentenceTransformer,
    query_embedding: torch.Tensor,
    threshold: float,
    chunk_mode: str,
    chunk_size: int,
    overlap: int,
    context_lines: int,
    show_scores: bool,
    batch_size: int = 64,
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

        # Encode batch
        embeddings = model.encode(texts, convert_to_tensor=True, show_progress_bar=False)

        # Compute similarities
        similarities = torch.nn.functional.cosine_similarity(
            query_embedding.unsqueeze(0), embeddings
        )

        # Yield matches above threshold
        for i, (line_num, text, start_line, end_line) in enumerate(batch):
            score = similarities[i].item()
            if score >= threshold:
                ctx_before, ctx_after = None, None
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

    return "  ".join(parts) if show_scores else " ".join(parts[:-1] + [parts[-1]]) if len(parts) > 1 else parts[0]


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
        description="VecGrep - Semantic similarity grep",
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
                             help=f"Fixed chunk size in tokens")
    parser.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP,
                        help=f"Overlap for fixed chunks (default: {DEFAULT_OVERLAP})")

    # Advanced options
    parser.add_argument("--model", default=DEFAULT_MODEL,
                        help=f"Model to use (default: {DEFAULT_MODEL})")
    parser.add_argument("--cpu", action="store_true",
                        help="Force CPU mode")
    parser.add_argument("--batch-size", type=int, default=64,
                        help="Batch size for encoding (default: 64)")

    args = parser.parse_args()

    # Print PyTorch/CUDA status
    print(f"PyTorch {torch.__version__}", file=sys.stderr, end="")
    if torch.cuda.is_available():
        print(f" | CUDA {torch.version.cuda} | {torch.cuda.get_device_name(0)}", file=sys.stderr)
    else:
        print(" | CPU only", file=sys.stderr)

    # Determine device
    device = "cpu" if args.cpu else ("cuda" if torch.cuda.is_available() else "cpu")

    # Load model (to stderr to not pollute output)
    print(f"Loading model ({device})...", file=sys.stderr, end=" ", flush=True)
    model = load_model(args.model, device)
    print("done", file=sys.stderr)

    # Encode query (BGE models need instruction prefix for queries)
    query_text = args.query
    if "bge" in args.model.lower():
        query_text = BGE_QUERY_PREFIX + args.query
    query_embedding = model.encode(query_text, convert_to_tensor=True, show_progress_bar=False)

    # Determine chunk mode
    if args.chunk_size:
        chunk_mode = "fixed"
    elif args.paragraph:
        chunk_mode = "paragraph"
    else:
        chunk_mode = "line"

    chunk_size = args.chunk_size or DEFAULT_CHUNK_SIZE
    print(args)

    # Process inputs
    has_files = bool(args.files)
    source_prefix = has_files  # Show source prefix when processing files

    def process_source(source_name: str, lines: List[Tuple[int, str]]):
        """Process a single source and print matches."""
        matches = process_input(
            source=source_name,
            lines=lines,
            model=model,
            query_embedding=query_embedding,
            threshold=args.threshold,
            chunk_mode=chunk_mode,
            chunk_size=chunk_size,
            overlap=args.overlap,
            context_lines=args.context,
            show_scores=args.scores,
            batch_size=args.batch_size,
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


if __name__ == "__main__":
    main()
