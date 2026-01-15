## VecGrep

VecGrep is a semantic-similarity grep tool, takes stdin (or file(s) or directories), and things to similarity-match to (for documents/text files/logs), and streams matching lines/chunks.
* back-end: python, GPU-acceleration, Xenova/bge-small-en-v1.5

### Use Cases

Log forensics: "find lines semantically similar to 'database connection timeout'" across gigabytes of logs
Code archaeology: find implementations similar to a concept or example snippet
Document search: find paragraphs relevant to a query across a corpus
Deduplication/clustering: find near-duplicate content

### Usage

# Stream mode (default) - the grep analogy
cat server.log | vecgrep "connection refused"
vecgrep "memory leak" app.log
vecgrep -r "auth failure" ./logs/

# Threshold (cosine similarity, default to 0.6?)
vecgrep -t 0.75 "payment error" tx.log

# Show similarity scores
vecgrep -s "null pointer" debug.log
# output: 0.823  debug.log:1442: NullPointerException in UserService.java

# Context lines (like grep -C)
vecgrep -C 3 "stack overflow" crash.log

# Chunking control (for docs, not line-oriented logs)
vecgrep --chunk-size 256 --overlap 64 "climate policy" papers/

### Chunking Strategies
Mode            Use Case               Flag
Line            Logs, code          --line (default)
Paragraph       Docs, markdown      --paragraph
Fixed tokens    Dense text          --chunk-size N
Sliding window  Overlapping context --overlap N


### Output format
Defaults to lines/chunks only

# With scores (-s)
0.847  filename:lineno: matched text

# notes
Models are 
* stored in ~/.cache/vecgrep/[modelname]
* if not downloaded yet, automatically downloaded from huggingface
** if huggingface download fails, fall back to downloading them from https://hf-mirror.com


