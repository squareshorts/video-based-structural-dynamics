# Reproducibility Environment

- Python: 3.10.11
- OS used for the checked run: Windows 10 / Codex desktop environment
- Package lock: `requirements.txt`
- Main random seed: 42
- Permutation-test seed: 42
- Covariate-increment bootstrap seed: 59 (`seed + 17`)

Run the full notebook-free pipeline with:

```bash
python run_all.py
```

or, where GNU Make is available:

```bash
make reproduce
```

The entry point writes `environment_lock.json`, `environment_lock.txt`, and
`reproducibility_summary.json` into the selected output directory.
