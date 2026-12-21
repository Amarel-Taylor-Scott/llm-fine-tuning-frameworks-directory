# Contributing

This is a curated directory of public **LLM fine-tuning tools**. Listings are
pointers to upstream projects/products (name, org, attributes, links) - no
third-party code is vendored.

## Add or update an entry

1. Edit [`data.py`](data.py) - add a `Tool(...)` with accurate org, category,
   language, supported methods, open-source flag, license, note, and a repo or
   homepage. Cite a source; omit anything you can't verify.
2. Run `python main.py generate` to refresh `README.md`.
3. Run `pytest -q`.
4. Open a PR linking the project.

## Quality bar

- Use `proprietary` for managed-only services; record the actual OSS license
  otherwise. Open-source entries must link a repository.
- `python main.py generate` must leave `README.md` unchanged in CI.
