# CAS 764 semantic compatibility project

This project evaluates whether established source-to-target attribute mappings are Direct, Repairable, Incompatible, or Uncertain. The pipeline builds mapping evidence, records a structured decision, checks it against the evidence, evaluates saved predictions against gold labels, and validates supported repairs.

## Project layout

- `data/madi/madi/` — 21 original MaDI mappings, source data, schemas, and evaluation labels.
- `data/madi/synthetic/` — 32 controlled cases extending the MaDI evaluation.
- `data/ocsf/` — the independent OCSF Network Activity benchmark, mappings, cases, and source documentation.
- `implementation/` — pipeline source and a [file and command guide](implementation/README.md).
- `experiments/madi/` — Astra and Qwen predictions, verification, evaluation, and repair results for the 53 MaDI mappings.
- `experiments/ocsf/` — Astra and Qwen predictions, verification, and evaluation results for the 29 OCSF cases.

The MaDI evaluation contains 53 mappings per model. The OCSF evaluation contains the fixed 29-case set per model. New experiments should use a separate output directory.
## Running the code

Install `implementation/requirements.txt`. Prediction and repair planning use one user-supplied OpenAI-compatible API connection. Set `CAS764_API_BASE_URL` to its HTTPS base URL and `CAS764_API_KEY_FILE` to a private text file containing only the key. The defaults are deliberately empty; keep the key file outside the repository. The API must serve the model identifiers configured in the implementation. See [implementation/README.md](implementation/README.md) for details.
