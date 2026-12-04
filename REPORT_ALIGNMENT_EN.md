# This repository: partial reproduction of the paper, and readiness for the draft

- Original project: *Language Models with Conformal Factuality Guarantees*, Christopher Mohri & Tatsunori Hashimoto, arXiv:2402.10978 — `https://github.com/tatsu-lab/conformal-factual-lm`
- Draft under review: *Conformal Uncertainty guarantee for Large Language Models based on Falsifiability and Compress Sensing*, Ghaffarian, Arashi, Amin.toosi, 18 Nov 2026, 53 pp.
- Local setup: `gemma3:27b` served by Ollama on a single RTX 3090; 50 inputs per dataset (MATH, NQ, FActScore)
- Written for co-authors, and for whoever implements the draft

## 0. Summary

- This repository is a **localized fork** of the official code. The scientific method is untouched; all changes are in the execution and measurement layer.
- The **original method runs end-to-end on local hardware**, and its statistical guarantee (empirical coverage) reproduces **exactly**.
- Utility results — how much is retained at a given coverage — agree with the paper on **MATH and NQ**. **FActScore does not reproduce**, because the support judge fails with a local model.
- As a **comparison bed for a new claim-level scoring method**, the repository is adequate and validated.
- The **draft as written cannot be run here today**: it needs a scoring engine (embeddings, entailment matrix, effective rank, compressed sensing), reference answers that are not in the repository, and a conformal design at the level of whole answers rather than claims. On top of that, the draft does not yet commit to a single method.
- **If the idea is recast at the claim level, this repository is sufficient** — and it offers something the draft cannot currently provide: human claim-level labels that let one measure the quality of the judge itself.

## 1. What is different from the original repository

The changes fall into four groups, none of them scientific:

1. **Local execution.** The model client points at a locally served open-weight model instead of a paid API, and the one dataset that was fetched over the network at run time is read from a committed file instead.
2. **Reproducibility.** A shared seed for all sampling, several separate requests instead of the batched sampling parameter (which the local server ignores), tolerant parsing so one malformed line no longer discards a whole output, and incremental loading of score files so long runs can resume.
3. **Measurement tooling.** A comparison harness implementing the paper's leave-one-out protocol (coverage, fraction removed, standard error, ranking AUC, Pareto), which can also take an externally computed score for a new method without overwriting the stored paper scores. Plus a single-GPU lock and a script for long runs.
4. **Packaging.** The code is run as a package from the repository root rather than from inside the source directory.

**What was not touched:** the conformal quantile and the leave-one-out protocol, the decomposition of an output into sub-claims and their recombination, all prompts, the `α` grid and the per-dataset correctness requirement, and — most importantly — the **data**: the same 50 inputs, the same claims, the same human annotations, and the same GPT-4 confidence scores as the paper. Nothing under the data directory has been modified.

One caution for readers of the results: the score files committed in the repository are the paper's published scores. Any number labelled "local" comes from re-running only the sampling-based score with the local model, and must be regenerated on a fresh clone.

## 2. What the draft asks for

The draft contains **two different frameworks** that have not been reconciled:

1. **Falsifiability via effective rank.** Extract key terms, expand them semantically, generate diverse pseudo-claims, build an entailment matrix against sampled outputs, and read an *effective rank* off its SVD as a measure of how falsifiable the output is; use that as a nonconformity score inside a conformal procedure.
2. **Conformal filtering over a candidate pool.** Generate K candidate answers per prompt, define an acceptability function against a reference (EM, F1, BERTScore, ROUGE), take the best acceptable candidate's score as the nonconformity score, calibrate a threshold, and guarantee that a conformal set contains at least one acceptable answer with probability `1−α`, including a weighted version under prompt shift.

The abstract, §1 and Algorithm 1 describe the first; §3–§9 describe the second. Algorithm 2 is marked "under development", the compressed-sensing section is a literature review without a reconstruction step, two formulas in Algorithm 1 are undefined or dimensionally inconsistent, and the results table is empty.

**Consequence for planning:** before implementing anything, the authors must decide which of the two is the paper's method and fix the final score formula. Until then "implementing the draft" targets a moving object.

## 3. Is this repository and this local setup enough?

| What the draft needs | Available here? |
|---|---|
| Conformal threshold, quantile, leave-one-out, coverage, removal curves | **Yes**, implemented and validated |
| Human acceptability labels at claim level | **Yes** — 293 / 294 / 408 labelled claims across the three datasets |
| Multiple sampled alternative outputs per prompt | **Yes** — five samples per input |
| A support / entailment judge producing a continuous score | **Yes, but weak** — the frequency score; unusable on FActScore (§5) |
| Recombining retained claims into a final output | Present but **disabled** in all three scripts |
| Term extraction, semantic expansion, embeddings, diverse pseudo-claims, entailment matrix, SVD/effective rank, compressed sensing | **No** — not implemented, and no embedding dependency is installed |
| Candidate pool of K full answers plus reference answers (EM/F1) | **No** — NQ has questions only, MATH has answers, FActScore is names; no summarization data at all |
| Controlled prompt shift with domain classifier / importance weights | **No** — 50 inputs, no split, no weighting code |

**Verdict.**

**(a) As a comparison bed for the original method: yes.** The paper's method is implemented here and validated — empirical coverage matches the paper exactly at every tested `α` on all three datasets, and all model-free scores reproduce to the digit. The harness accepts a new score computed elsewhere, runs it through the same leave-one-out protocol, and reports it next to the existing methods without overwriting the paper's cache.

**(b) For the draft as written (§3–§9): no.** Three independent gaps:

1. **Scoring engine** — embeddings, diverse pseudo-claim generation, entailment matrix, SVD/effective rank, compressed-sensing reconstruction: none of it exists, and the dependencies are not installed. The only shared piece is multiple sampling of the model.
2. **Reference data for acceptability** — the draft's criteria need ground-truth answers. The repository has them for MATH only; not for NQ, and not for any summarization task.
3. **Conformal redesign** — the draft's coverage event is "the set contains an acceptable answer"; the repository's is "every retained claim is correct". The quantile mathematics is the same, but the event, the acceptability function and the utility measure all have to be redefined. Coverage numbers from the two frameworks mean different things and must never be pooled in one table.

**(c) If the idea is recast at the claim level: yes, and this is the recommended path.** Treat each claim as a candidate, mark it acceptable when its human label is correct or supported, compute the draft's falsifiability score for each claim, and require that all retained claims be correct with probability `1−α`. Then the new method is directly comparable with the paper's baseline (same coverage event, same removal measure), the human labels let one audit the judge, and the existing harness evaluates it with no modification.

**Two cautions.**

- **Audit the judge before building on it.** The draft depends on an entailment judge and on embeddings. Experience in this repository shows that this class of judge, driven by the local model, is near-useless on FActScore (§5). Measure the judge's ranking quality on the labelled claims first; the paper never does this, so it is a reportable contribution in itself.
- **Compare against the right baseline.** A method that uses an LLM must be compared with the locally recomputed scores, not with the paper's fixed GPT-4 scores. Comparing "my method with a local model" against "GPT-4 numbers from the paper" compares two different things.

## 4. How well does the local run agree with the paper?

Short version, without the per-method tables:

- **The statistical guarantee reproduces exactly.** Empirical coverage is identical to the paper's at all five tested `α` on all three datasets, and lands on the nominal `1−α` (e.g. 0.90 at `α = 0.10`). This is the strongest evidence that the conformal machinery and the leave-one-out protocol are implemented correctly, and it does not depend on the language model at all.
- **Everything that does not call a model reproduces to the digit** — the confidence baseline, the ordinal baseline and the oracle. The random baseline differs only by sampling noise.
- **MATH: consistent.** The ordering of methods is the same as in the paper, the retained fraction at matched coverage is of the same order, and the direction of the improvement matches the paper's narrative. The local run is slightly more favourable to the frequency score.
- **NQ: consistent.** Retained fractions are close to the paper's, and the locally recomputed score ranks slightly better than the published one. At high `α` the score saturates and almost nothing is removed — a property of the score, not an advantage.
- **FActScore: not reproduced.** Ranking quality collapses to chance and the locally computed score ends up worse than the trivial baselines — the opposite of the paper.
- **Overall: a partial reproduction.** Validity is exact; utility is consistent on two of three datasets; one dataset fails for a diagnosable reason.

## 5. Why FActScore fails

The claims and labels are identical to the paper's, so scores can be compared row by row. They are essentially uncorrelated. The reason is not the conformal layer but the scoring function: for a name-shaped prompt, the sampled alternative answer frequently describes a *different* person with the same name, so the judge marks correct claims as contradicted. The score therefore measures "did the alternative answer talk about the same entity", not "is the claim true".

MATH and NQ are unaffected because the prompt is a question and the alternative answers answer the same question. This is a failure mode of the local setup that does not appear in the paper, where alternatives were generated with a model that stayed on the same entity.

## 6. Limitations

1. 50 inputs per dataset; standard errors are wide, and differences of a few points should not be read as significant.
2. Only five `α` values are used in the comparison grid; the paper's figures have more points.
3. The "paper" column is the paper's committed score cache re-evaluated with the same protocol, not a digitization of the published figures.
4. The factuality baseline is structurally identical, because outputs and labels are the paper's; it is not evidence of regenerating the paper with a local model.
5. Reproducibility is conditional: the seed is fixed in code, but local-model output depends on model version, quantization and hardware.
6. The FActScore failure means the locally computed frequency score must not be used as a baseline on that dataset.

## 7. Recommendations

1. **Decide the method first.** Pick one of the two frameworks and fix the score formula; the draft currently supports two incompatible readings.
2. **Recast the idea at the claim level** and plug the resulting score into the existing comparison harness. This is the cheapest path to a defensible comparison with the paper.
3. **Validate the judge and the embeddings** on the labelled claims before building the method on top of them.
4. **If the candidate-pool framework is kept, obtain new data**: reference answers for NQ (or move to a dataset that has them), a summarization dataset, and a controlled prompt-shift split. None of these exist here.
5. **Keep the two coverage definitions apart** in any table, and compare LLM-based methods only against locally computed baselines.
6. **Update the README** so a newcomer can run the code as a package, set the model and seed through environment variables, and use the long-run script.

## 8. Reproducing

```bash
# compare methods on the locally recomputed artifacts (no model needed)
python -m src.compare_methods --dataset MATH      --methods random baseline gpt "frequency+gpt" optimal
python -m src.compare_methods --dataset nq        --methods random baseline gpt "frequency+gpt" optimal
python -m src.compare_methods --dataset factscore --methods random baseline gpt frequency optimal

# add a new method's scores without touching the stored ones
python -m src.compare_methods --dataset MATH \
    --extra-scores out/my_idea_scores.json --extra-name my-idea

# rebuild the local artifacts (needs the local model server running)
./run_heavy.sh math --clean
./run_heavy.sh nq --clean
./run_heavy.sh factscore --clean
```

Stages that call the model dominate the cost (roughly an hour per dataset on one RTX 3090 for the sampling-based score); thresholding, coverage, ranking and removal curves take seconds and no GPU.
