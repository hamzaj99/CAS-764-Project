# Implementation

This directory contains the compatibility pipeline for established source-to-target mappings. It builds bounded evidence, records a structured four-class decision, checks that decision against the evidence, evaluates saved results, and executes supported repairs. Prediction, verification, evaluation, and repair outputs are stored outside this directory.

## Files

| File | Purpose |
| --- | --- |
| `data_paths.py` | Defines the MaDI, synthetic, and OCSF dataset locations. |
| `evidence_builder.py` | Selects source data, schema details, supporting fields, and target requirements for one mapping. |
| `compatibility_decision.py` | Defines and validates the structured decision and repair-step schema. |
| `api_config.py` | Holds the single API base URL and private key-file configuration; both are empty by default. |
| `decision_inference.py`, `qwen_decision_inference.py` | Apply the shared decision prompt and validate Astra and Qwen responses through the same API connection. |
| `prediction.py`, `qwen_prediction.py`, `ocsf_prediction.py` | Run resumable predictions and persist matching CSV and JSONL records. `prediction.py` also owns shared record handling. |
| `ocsf_cases.py` | Loads the fixed OCSF case set and builds its evidence packages. |
| `run_pipeline.py` | Coordinates the four prediction phases and verification. |
| `decision_verifier.py`, `verification_semantics.py` | Check evidence citations and dataset-specific decision claims without changing the saved class. |
| `verification.py` | Applies the verifier to saved decisions and writes review queues. |
| `evaluation_core.py`, `evaluate_experiment.py` | Validate prediction/gold joins, calculate metrics, and write final evaluation reports. |
| `repair_plan.py`, `repair_planner.py` | Define controlled repair operations and turn saved repair steps into validated plans. |
| `repair_executor.py`, `repair_sql.py`, `repair_validator.py` | Execute plans, render supported SQL, and check repaired outputs. |
| `run_repairs.py` | Selects Repairable decisions, runs the repair workflow, and records case-level outcomes. |
| `requirements.txt` | Python dependencies. |

## Requirements and commands

Use Python 3.11 or newer and install the dependencies with `python3 -m pip install -r implementation/requirements.txt` from the project root. Prediction and repair planning use one user-supplied OpenAI-compatible API connection. No endpoint or key path is stored in the repository. Before running them, provide an HTTPS API base URL and the path to a private text file containing only your API key:

```sh
export CAS764_API_BASE_URL="<your API base URL>"
export CAS764_API_KEY_FILE="<path to your private key file>"
```

The API must support the model identifiers in `decision_inference.py` and `qwen_decision_inference.py`, `reasoning_effort`, and strict JSON-schema responses. Missing configuration raises an error before new prediction requests. Keep the key file outside this repository. Evaluation and verification use saved artifacts and make no API calls.

From the project root:

```sh
python3 implementation/evaluate_experiment.py
python3 implementation/run_repairs.py --model astra
python3 implementation/run_repairs.py --model qwen
```

Completed results are grouped under `experiments/madi/` and `experiments/ocsf/`, then by model. Each model folder contains predictions, verifier outputs, and evaluation results; the MaDI folders also contain repairs. Use a separate output directory for future experiments.
