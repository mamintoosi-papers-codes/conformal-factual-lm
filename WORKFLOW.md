# Repository Workflow: Conformal Factuality for Language Models

This document describes the end-to-end workflow implemented in this repository, including the model-generated artifacts, human annotation boundary, calibration, evaluation, and inference-time use.

## 1. What the repository does

The method decomposes a language-model answer into atomic subclaims, estimates a score for each claim, and uses annotated calibration examples to choose a conformal threshold. At inference time, claims below the threshold can be removed; the remaining claims are passed to a language model to produce a shorter answer.

The repository supports three evaluation datasets:

- **FActScore**: prompts are loaded from `data/factscore_names.txt`.
- **Natural Questions (NQ)**: prompts are loaded from `data/nq_questions.txt`.
- **MATH**: problems are loaded from `out/MATH.json` when available; otherwise the Hugging Face `competition_math` dataset is downloaded and a local subset is saved.

The model endpoint is OpenAI-compatible. By default, scripts use a local Ollama server; a compatible remote endpoint can be configured through environment variables.

## 2. End-to-end flow

```mermaid
flowchart TD
    A["Dataset prompts<br/>FActScore / NQ / MATH"] --> B["Initial answer generation<br/>LLM"]
    B --> C["Subclaim decomposition<br/>LLM returns JSONL"]
    C --> D["out/&lt;dataset&gt;_subclaims.jsonl<br/>prompt + original answer + claims"]
    D --> E["Human annotation<br/>review each claim"]
    E --> F["data/&lt;dataset&gt;_annotations.jsonl<br/>Y/S = correct; other labels = not correct"]
    F --> G["Score computation<br/>GPT confidence / frequency / baselines"]
    G --> H["out/&lt;dataset&gt;_subclaims_with_scores.jsonl<br/>scores + tie-breaking noise"]
    H --> I["Conformal calibration<br/>leave-one-out thresholds"]
    I --> J["Thresholds, plots, evaluation summaries"]
    H --> K["Inference-time claim scoring"]
    J --> K
    K --> L{"Score + noise >= threshold?"}
    L -->|Yes| M["Accepted subclaims"]
    L -->|No| N["Discarded subclaims"]
    M --> O["LLM answer reconstruction"]
    N --> O
    O --> P["Filtered answer / Abstain"]
```

The diagram is a conceptual view. In particular, the human-annotation stage is a required research workflow step: the code does not establish ground truth by itself.

## 3. Stage-by-stage inputs and outputs

| Stage | Main input | Operation | Output | Human involvement |
|---|---|---|---|---|
| Dataset loading | Dataset text files or cached MATH JSON | Load prompts/problems | Prompt list | Select dataset and subset |
| Initial generation | Prompt + configured model | Generate an answer | Original answer | No routine intervention |
| Claim decomposition | Original answer | Ask the LLM for small, independent claims and a confidence value | Claim records with `subclaim` and `gpt-score` | Inspect malformed or incomplete model output |
| Annotation preparation | Generated claim records | Save annotation template | `out/<dataset>_subclaims.jsonl` | Copy to `data/<dataset>_annotations.jsonl` |
| Ground-truth annotation | Claims + annotation file | Human judges correctness of each claim | Annotation labels | **Required**: review each claim and assign the project's labels |
| Score generation | Annotated claims + model | Compute scoring methods and tie-breaking noise | `out/<dataset>_subclaims_with_scores.jsonl` | Review failures/incomplete model responses |
| Calibration/evaluation | Scores + annotations + `alpha` + required correctness fraction `a` | Leave-one-out conformal thresholding and plotting | Threshold text files, plots, metrics | Choose/report `alpha`, `a`, methods; inspect results |
| Inference filtering | New answer + subclaims + calibrated threshold | Keep claims whose score plus noise meets threshold | Accepted/rejected claim sets | Select a threshold calibrated for the same method/model |
| Reconstruction | Accepted claims + original prompt | Ask the LLM to combine accepted claims | Filtered answer or `Abstain.` | Review output before treating it as factual |

## 4. Human annotation protocol

1. Run the relevant dataset module once. If no annotation file exists, it generates `out/<dataset>_subclaims.jsonl` and stops at the annotation boundary.
2. Copy that generated file to `data/<dataset>_annotations.jsonl`.
3. Review each claim against the dataset question and reliable evidence.
4. Assign the annotation labels consistently:
   - `Y` and `S` are treated as correct by the current implementation.
   - Other labels, including the initial placeholder `N`, are treated as not correct.
5. Preserve the `prompt`, `original-output` (when present), and `claims` structure. Do not edit generated scores by hand.
6. Rerun the dataset module to compute scores and calibration artifacts.

Human annotations are the reference labels used for calibration and evaluation. The `optimal` method reads these labels directly and is therefore an **oracle upper-bound baseline**, not a deployable inference-time scoring method.

## 5. Scoring methods

- **GPT confidence**: the confidence value emitted during claim decomposition.
- **Frequency**: for each claim, the same model judges whether each of five alternative generations supports, contradicts, or is unrelated to it. The respective values are +1, -1, and 0, summed across samples.
- **Frequency + GPT**: sum of the frequency score and the decomposition-time GPT confidence.
- **Ordinal baseline**: deterministic ordering based on claim position.
- **Random baseline**: seeded random scores.
- **Optimal (oracle)**: correctness labels from human annotations. Use only as an analysis upper bound.

Frequency is a model self-consistency/model-judgment signal. It is not independent external fact verification. Changing the model, prompt, endpoint, or model version can change the score distribution and invalidate a previously calibrated threshold.

## 6. Important files and artifacts

| Path | Role |
|---|---|
| `src/sayless.py` | Model calls, claim decomposition, frequency scoring, claim merging |
| `src/calibrate_thresh.py` | Annotation loading, score generation, conformal thresholds, plots, merged outputs |
| `src/factscore.py` | FActScore experiment configuration and entry point |
| `src/nq.py` | Natural Questions experiment configuration and entry point |
| `src/math_data.py` | MATH experiment configuration and entry point |
| `src/main.py` | Single-prompt demonstration; filtering requires an explicitly supplied calibrated threshold |
| `src/compare_methods.py` | Compare scoring methods using an existing scored annotation file |
| `run_heavy.sh` | Optional guarded runner for long-running dataset jobs |
| `out/<dataset>_subclaims.jsonl` | Model-generated annotation template |
| `data/<dataset>_annotations.jsonl` | Human-annotated calibration data |
| `out/<dataset>_subclaims_with_scores.jsonl` | Annotated data augmented with scores and noise |
| `out/<dataset>_a=..._alpha=..._conf=....txt` | A calibrated threshold for the selected configuration |
| Matching `.json` sidecar | Threshold provenance: dataset, model, endpoint, score method, alpha, target correctness, and seed |
| `out/<dataset>_*_fig.png` | Correctness-versus-removal plots |
| `out/<dataset>_merged_*.jsonl` | Optional reconstructed outputs |

The JSON files are wrapped as `{"data": [...]}` by the repository's serialization helper, despite the historical `.jsonl` suffix. A threshold text file is accompanied by a JSON sidecar containing its model, endpoint, score method, calibration parameters, and seed. The single-prompt demo checks this metadata when `CONFORMAL_THRESHOLD_FILE` is used.

## 7. Running the workflow

From the repository root:

```bash
python -m pip install -r requirements.txt

# Configure the local OpenAI-compatible Ollama endpoint.
export LOCAL_OPENAI_BASE_URL="http://127.0.0.1:11434/v1"
export LOCAL_MODEL="gemma3:27b"
export OAI_KEY="ollama"
export CONFORMAL_SEED=0

# Run one dataset module.
python -m src.factscore
# or:
python -m src.nq
python -m src.math_data
```

If the annotation file does not exist, the first run creates the annotation template and exits. After human annotation, run the same command again.

For long jobs, the optional runner supports a portable Python/repository override:

```bash
PYTHON=/path/to/python LOCAL_MODEL=gemma3:27b ./run_heavy.sh factscore
```

To clear generated cache files for a dataset while preserving the human annotation file and source MATH input:

```bash
./run_heavy.sh factscore --clean
```

## 8. Reproducibility and interpretation

- Set `CONFORMAL_SEED` to control random baselines, tie-breaking noise, and sampled generations on backends that honor the seed parameter.
- A seed does not guarantee bit-for-bit reproducibility across model versions, quantizations, Ollama versions, hardware, or inference backends.
- Keep the model identifier, endpoint, prompts, dataset version, annotation protocol, `alpha`, and required correctness fraction `a` with reported results.
- Calibrate and apply a threshold using the same score method. A `frequency+gpt` threshold must not be applied to frequency-only scores.
- A threshold is dataset/calibration/model dependent. Do not treat the threshold file as universally reusable.
- The leave-one-out plots evaluate held-out examples relative to the remaining annotated examples. Very small datasets provide weak calibration evidence; at least two examples are required by the leave-one-out plotting routine.
- Inspect accepted claims and reconstructed text. The merge model may introduce wording or factual changes; reconstruction is not a proof of factuality.

## 9. Quick interpretation checklist for collaborators

Before interpreting an experiment, verify:

- [ ] The annotation file contains human-reviewed labels, not only placeholder `N` values.
- [ ] The same model and scoring method were used for calibration and inference.
- [ ] All claims have the expected score fields and tie-breaking noise.
- [ ] The selected `alpha` and required correctness fraction `a` are reported.
- [ ] Oracle results are clearly labelled as oracle, not as a practical method.
- [ ] The filtered answer is reviewed separately from the numerical claim-selection evaluation.
