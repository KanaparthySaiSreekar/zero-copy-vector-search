# Zero-Copy Vector Search

A vector search library in Rust with Python bindings. Vectors stay in a memory-mapped file on disk, so a dataset can be larger than RAM.

## How it works

- **Storage:** vectors live in a simple binary `.vec` file (32-byte header, then raw `f32` values) opened with `mmap`. The operating system pages in only what a query touches.
- **Index:** an HNSW graph for approximate nearest-neighbour search. The graph itself is kept in memory.
- **Distance:** L2 and cosine, with AVX2/FMA code chosen at runtime and a scalar fallback.
- **Python API:** built with PyO3 and maturin.

## Example

```python
from zero_copy_search import VectorStore, HNSWIndex

VectorStore.create("vectors.vec", vectors)      # a list of lists of floats
store = VectorStore.open("vectors.vec")         # memory-mapped, not loaded

index = HNSWIndex(store, m=16, ef_construction=200, metric="l2")
index.build()
results = index.search(query, k=10, ef=50)      # [(id, distance), ...]
```

[examples/basic_usage.py](examples/basic_usage.py) also compares the result with an exact search. [examples/sentence_transformers_example.py](examples/sentence_transformers_example.py) does semantic search over text.

## Build

```bash
pip install maturin numpy
maturin develop --release
python examples/basic_usage.py
pytest tests/
```

## Status

Prototype.

- **Known issue:** it does not compile at the moment. `src/lib.rs` uses the `Bound` API from PyO3 0.21, but `Cargo.toml` asks for PyO3 0.20.
- No benchmarks yet. Figures in earlier versions of this README were not backed by a benchmark in the repository, so they have been removed.
- The index is rebuilt each run; it is not saved to disk.

## License

MIT
