# Contributing

Submit changes on a feature branch via pull request. Keep code comments, docstrings, and commit messages in English; update both English and Chinese documentation (`README.md` / `README.zh-CN.md` and `guides/*.md` / `guides/*.zh-CN.md`) when public interfaces or behavior change.

Public configuration goes through Foundry's typed Python parameters rather than config files or environment variables. See [guides/research.md](../guides/research.md) for API conventions.

## Static checks

Run the repository linter and schema checks before opening a pull request:

```bash
python -m pip install --upgrade "pip>=25.1"
python -m pip install 'pre-commit>=4.3,<5'
python -m pre_commit run --all-files
```

CI builds the C++ extensions from the root `README.md` commands using NumPy from the `client` group. It also verifies `data/SHA256SUMS` and `guides/benchmarks/**/summary.json`.

## Python dependency changes

Explain which feature, compatibility fix or security advisory requires a higher minimum version. Check the proposed range against the environments in the relevant benchmark reports.

On Linux with Python 3.13, CI resolves `mining` (including `runtime` and `client`) and `monitor` once per CuPy group, keeping `cuda12` and `cuda13` separate. This checks wheel availability and dependency constraints. It does not run Foundry, check GPU drivers or reproduce numerical results.

## Repository hygiene

Do not commit credentials, `.env*` files, local runtime directories (`var/`, `tmp/`, `logs/`, `output/`), build artifacts (`*.so`, `__pycache__/`), or raw benchmark dumps (`*.tar.gz`, `*.npz`, JUnit XML, HTML reports). Published benchmark directories under `guides/benchmarks/` keep only bilingual Markdown summaries, CSV tables, and `summary.json`.
