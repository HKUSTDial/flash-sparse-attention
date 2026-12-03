# Flash Sparse Attention

Flash Sparse Attention provides optimized attention implementations.

Start with the [backend guide](api_reference.md) for backend selection, supported features, usage
examples, testing, and benchmarking. The [API reference](api.md) is generated from the Triton and
Gluon Python docstrings.

## Local Preview

Install the documentation dependencies:

```bash
pip install .[docs]
```

Start the local documentation server:

```bash
mkdocs serve
```

Build the static site:

```bash
mkdocs build --strict
```

## Documentation Layout

- [Backend Guide](api_reference.md) documents automatic dispatch and backend capabilities.
- [Triton API](api.md) documents `flash_sparse_attn.ops.triton.interface`.
- [Gluon API](api.md) documents `flash_sparse_attn.ops.gluon.interface`.
