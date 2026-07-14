# Contributing to lesionkit

Thanks for your interest in contributing. This project is small enough that a light-weight process is appropriate.

## Reporting bugs

Open an issue on GitHub. Please include:

- A minimal reproducible example (small synthetic data is fine)
- The error message and traceback
- Your `lesionkit`, Python, and OS versions
- Whether PALM was involved (VLSM issues)

## Requesting features

Also via a GitHub issue. Describe the analysis you're trying to run and why the current API doesn't support it. If you have a design suggestion, sketch a proposed API.

## Contributing code

1. Fork the repo, clone your fork, and create a feature branch.
2. Install in development mode: `pip install -e .[dev]`
3. Run tests before committing: `pytest`
4. Format and lint: `ruff format . && ruff check .`
5. Add or update tests for your change.
6. Open a pull request with a clear description of the change and its rationale.

## Coding style

- Follow the existing style. `ruff format` is the source of truth.
- Type-hint public functions.
- Write docstrings in NumPy style.
- Prefer readable code over clever code. This is scientific software; correctness matters more than performance in most places.
- Add tests for new functionality. Use `tests/synth.py` helpers to build small synthetic datasets.

## Documentation

Docs are in `docs/`, built with Sphinx. Update the API reference and, where relevant, the tutorial notebooks in `examples/` if your change affects the user-facing API.

## Scientific correctness

For statistical methods, cite the primary reference in the docstring and match the paper's terminology. If you're implementing something novel, include a short justification and, ideally, a test comparing against an established implementation (e.g., PALM for permutation tests).

## Contact

For questions that don't fit an issue, email emily.dennis@utah.edu.
