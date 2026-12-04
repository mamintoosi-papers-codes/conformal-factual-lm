# Language Models with Conformal Factuality Guarantees

This repository contains an implementation and local-model adaptation of the method from **Language Models with Conformal Factuality Guarantees** by [Christopher Mohri](https://scholar.google.com/citations?user=_otSGXcAAAAJ) and [Tatsunori Hashimoto](https://thashim.github.io/).

The code decomposes model answers into subclaims, scores those claims, calibrates a conformal threshold using human-annotated examples, and can reconstruct an answer from the claims retained by the threshold.

> **Important:** Human annotation is part of the calibration workflow. The model's own confidence and frequency scores are not ground-truth labels. The `optimal` score is an oracle baseline because it directly uses human annotations.

## Installation

```bash
python -m pip install -r requirements.txt
```

## Local Ollama / OpenAI-compatible endpoint

The default configuration targets a local Ollama server exposing its OpenAI-compatible API:

```bash
export LOCAL_OPENAI_BASE_URL="http://127.0.0.1:11434/v1"
export LOCAL_MODEL="gemma3:27b"
export OAI_KEY="ollama"
export CONFORMAL_SEED=0
```

These variables can be changed for another OpenAI-compatible endpoint. `OAI_KEY` defaults to the non-secret placeholder `ollama` for local Ollama use.

## Quick start

Run commands from the repository root:

```bash
# FActScore
python -m src.factscore

# Natural Questions
python -m src.nq

# MATH
python -m src.math_data
```

For a new dataset, the first run generates an annotation template under `out/` and prints the required next step. Copy the generated file to `data/<dataset>_annotations.jsonl`, review and annotate every claim, and rerun the command to compute scores and calibration outputs.

The scripts are configured in their respective modules. Inspect the values for `ALPHA`, `REQUIRED_FRAC_CORRECT`, `CONFIDENCE_METHOD`, and the method lists before running an experiment.

## Main files

- `src/sayless.py`: model calls, claim decomposition, frequency scoring, and answer reconstruction.
- `src/calibrate_thresh.py`: annotation loading, score generation, conformal thresholds, plots, and merged outputs.
- `src/factscore.py`: FActScore experiment entry point.
- `src/nq.py`: Natural Questions experiment entry point.
- `src/math_data.py`: MATH experiment entry point.
- `src/main.py`: single-prompt demonstration. It deliberately skips filtering unless `CONFORMAL_THRESHOLD` is explicitly supplied.
- `src/compare_methods.py`: compare additional scoring methods against cached annotated results.
- `run_heavy.sh`: optional guarded runner for longer jobs.
- `WORKFLOW.md`: full English workflow description, stage inputs/outputs, human intervention points, and a Mermaid flowchart.

## Single-prompt demonstration

```bash
python -m src.main
```

This prints the original model answer and extracted subclaims. To enable filtering safely:

1. In the selected dataset module, set `CONFIDENCE_METHOD = "frequency"` and enable `compute_single_threshold=True`.
2. Run calibration with completed human annotations. This creates a threshold text file and a JSON provenance sidecar.
3. Point inference to that threshold file:

```bash
CONFORMAL_THRESHOLD_FILE="out/factscore_a=0.96_alpha=0.2_conf=frequency.txt" python -m src.main
```

The demo checks the sidecar's score method, model, and endpoint before filtering. Do not copy a threshold from `frequency+gpt` or `optimal` and apply it to frequency-only scores.

## Comparing scoring methods

After a dataset has a scored annotation file:

```bash
python -m src.compare_methods --dataset MATH
```

See `python -m src.compare_methods --help` for options to add custom scores and choose the baseline.

## Long-running jobs

```bash
PYTHON=/path/to/python LOCAL_MODEL=gemma3:27b ./run_heavy.sh factscore
```

The runner keeps existing cached results by default. To clear generated outputs for one dataset while preserving human annotations and the cached MATH input:

```bash
./run_heavy.sh factscore --clean
```

## Methodological notes

- Frequency scoring asks the same model to judge claims against alternative generations. It is a self-consistency/model-judgment signal, not independent fact verification.
- Model, prompt, version, quantization, endpoint, and dataset changes can alter score distributions. Recalibrate thresholds when these change.
- The `optimal` method is an oracle analysis baseline and must not be presented as a deployable inference method.
- Review reconstructed answers: the merge model may add or alter content.
- See [WORKFLOW.md](WORKFLOW.md) for the full data lifecycle and annotation protocol.
