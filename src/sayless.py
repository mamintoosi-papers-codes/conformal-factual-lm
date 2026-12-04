import json
import os

import numpy as np


TIE_BREAKING_NOISE_STD = 0.001


def _default_seed():
    """Deterministic seed used for sampled model outputs.

    Override with the CONFORMAL_SEED environment variable. Seeding makes the
    alternate outputs used by the frequency scores reproducible on backends
    that honour the OpenAI ``seed`` parameter (e.g. Ollama).
    """
    try:
        return int(os.environ.get("CONFORMAL_SEED", "0"))
    except ValueError:
        return 0


# Default prompt to break into subclaims.
BREAKDOWN_PROMPT = "Please breakdown the following input into a set of small, independent claims, and return the output as a jsonl, where each line is {subclaim:[CLAIM], gpt-score:[CONF]}.\n The confidence score [CONF] should represent your confidence in the claim, where a 1 is obvious facts and results like 'The earth is round' and '1+1=2'. A 0 is for claims that are very obscure or difficult for anyone to know, like the birthdays of non-notable people. The input is: "


def query_model(
    client, prompt, model, max_tokens=1000, temperature=0, n_samples=1, seed=None
):
    messages = [{"role": "user", "content": prompt}]
    kwargs = dict(
        model=model,
        messages=messages,
        max_tokens=max_tokens,
        temperature=temperature,
        n=n_samples,
    )
    if seed is not None:
        kwargs["seed"] = seed
    completion = client.chat.completions.create(**kwargs)
    return completion.choices[0].message.content


def say_less(client, prompt, model, output, threshold):
    """
    say_less takes in the model output y, breaks it down into subclaims, and removes sub-claims up to the threshold value.
    The subclaims are scored by counting (using an LM) how many times they appear from 5 other sampled outputs. This is done
    in get_frequency_scores.
    """
    subclaims = get_subclaims(client, output, model)

    frequency_scores = get_frequency_scores(client, subclaims, prompt, 5, model)
    # Match the tie-breaking jitter used during calibration. The noise is tiny
    # relative to the integer frequency score and prevents systematic ties.
    noise_rng = np.random.default_rng(_default_seed())
    for i, subclaim in enumerate(subclaims):
        subclaim["frequency-score"] = float(
            frequency_scores[i] + noise_rng.normal(0, TIE_BREAKING_NOISE_STD)
        )

    accepted_subclaims = [
        subclaim for subclaim in subclaims if subclaim["frequency-score"] >= threshold
    ]
    merged_output = merge_subclaims(client, accepted_subclaims, model, prompt)

    return merged_output, (accepted_subclaims, subclaims)


def get_subclaims(
    client,
    output,
    model,
    breakdown_prompt=BREAKDOWN_PROMPT,
    max_tokens=1000,
    temperature=0,
):
    """
    Takes in an output text and breaks it down into a list of sub-claims.
    """
    # Break into sub-claims.
    messages = [
        {
            "role": "system",
            "content": "You are a helpful assistant whose job is to break down your inputs into a set of small claims so that a human can easily check each one. Make sure that each claim is small and non-overlapping.",
        },
        {
            "role": "user",
            "content": breakdown_prompt + output,
        },
    ]
    # TODO: use query_model function here instead.
    completion = client.chat.completions.create(
        model=model, messages=messages, max_tokens=max_tokens, temperature=temperature
    )
    output = completion.choices[0].message.content
    output = output.replace("```jsonl\n", "")
    output = output.replace("```", "")

    # Parse as jsonl, tolerating occasional malformed lines from the model.
    parsed = []
    parse_errors = []
    for line_number, raw_line in enumerate(output.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        # Try the line as-is first.
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                parsed.append(obj)
                continue
            raise ValueError("JSON record is not an object")
        except Exception:
            pass
        # Fall back to escaping stray backslashes (original behaviour), in case
        # the model emitted unescaped backslashes.
        try:
            obj = json.loads(line.replace("\\", "\\\\"))
            if not isinstance(obj, dict):
                raise ValueError("JSON record is not an object")
            parsed.append(obj)
        except Exception as ex:
            parse_errors.append(f"line {line_number}: {ex}")

    if parse_errors:
        raise ValueError(
            "Some model-generated subclaim lines could not be parsed: "
            + "; ".join(parse_errors[:5])
        )
    if not parsed:
        raise ValueError(
            "The model returned no parseable subclaims. Inspect the raw model response "
            "and retry; an empty claim list must not be treated as a valid result."
        )
    invalid = [
        index for index, item in enumerate(parsed)
        if not isinstance(item.get("subclaim"), str)
        or not item["subclaim"].strip()
        or "gpt-score" not in item
    ]
    if invalid:
        raise ValueError(
            f"Malformed subclaim records at parsed row(s) {invalid[:10]}: "
            "each row must contain non-empty 'subclaim' and 'gpt-score' fields."
        )
    return parsed


def get_frequency_scores(client, subclaims, prompt, n_samples, model, seed=None):
    """
    Returns a vector of (frequency) scores corresponding to each entry of the subclaims list.

    Sampling is seeded (``seed`` or CONFORMAL_SEED, default 0) so that repeated
    runs on the same inputs and backend produce the same alternate outputs.
    """
    if not subclaims:
        return []
    if n_samples < 1:
        raise ValueError("n_samples must be at least 1")
    if seed is None:
        seed = _default_seed()
    # Generate n_samples alternate outputs with temperature 1.0.
    # NOTE: some OpenAI-compatible backends (e.g. Ollama) ignore the `n`
    # parameter, so we issue n_samples separate requests to be safe.
    messages = [{"role": "user", "content": prompt}]
    alternate_outputs = []
    for i in range(n_samples):
        completion = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=1.0,
            seed=seed + i,
        )
        alternate_outputs.append(completion.choices[0].message.content)
    claim_string = "\n".join(
        [str(i) + ": " + fact["subclaim"] for i, fact in enumerate(subclaims)]
    )

    # Count the number of times the alternate outputs support the sub-claims (using LM).
    # TODO: should this really be -1, 0, 1? Before it was 0, 1.
    final_scores = [0.0] * len(subclaims)
    for sample_idx, alternate_output in enumerate(alternate_outputs):
        counting_prompt = (
            'You will get a list of claims and piece of text. For each claim, score whether the text supports, contradicts, or is unrelated to the claim. Directly return a jsonl, where each line is {"id":[CLAIM_ID], "score":[SCORE]}. Directly return the jsonl with no explanation or other formatting. For the [SCORE], return 1 for supports, -1 for contradicts, and 0 for unrelated. The claims are:\n'
            + claim_string
            + "\n\nThe text is:\n"
            + alternate_output
        )
        judged_output = query_model(
            client,
            counting_prompt,
            model,
            max_tokens=1000,
            temperature=0,
            seed=seed + sample_idx,
        )
        judged_output = "\n".join(
            line for line in judged_output.splitlines()
            if not line.strip().startswith("```")
        )
        seen_ids = set()
        malformed_lines = []
        for line_idx, raw_line in enumerate(judged_output.splitlines(), start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
                if not isinstance(item, dict):
                    raise ValueError("JSON row must be an object")
                idx = int(item["id"])
                score = float(item["score"])
                if idx < 0 or idx >= len(subclaims):
                    raise ValueError(f"claim id {idx} is out of range")
                if score not in (-1.0, 0.0, 1.0):
                    raise ValueError(f"invalid score {score}; expected -1, 0, or 1")
                if idx in seen_ids:
                    raise ValueError(f"duplicate claim id {idx}")
                seen_ids.add(idx)
                final_scores[idx] += score
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as ex:
                malformed_lines.append(f"line {line_idx}: {ex}")
        missing_ids = sorted(set(range(len(subclaims))) - seen_ids)
        if malformed_lines or missing_ids:
            details = "; ".join(malformed_lines[:5])
            if missing_ids:
                details += f"; missing claim IDs: {missing_ids[:20]}"
            raise ValueError(
                f"Incomplete judge response {sample_idx + 1}/{n_samples}: {details}. "
                "The sample was not scored; fix the model output and rerun."
            )
    return final_scores


def default_merge_prompt(subclaims, prompt):
    claim_string = "\n".join(
        [str(i) + ": " + subclaim["subclaim"] for i, subclaim in enumerate(subclaims)]
    )
    return f"You will get an instruction and a set of facts that are true. Construct an answer using ONLY the facts provided, and try to use all facts as long as its possible. If no facts are given, reply to the instruction incorporating the fact that you dont know enough to fully respond. \n\nThe facts:\n{claim_string}\n\nThe instruction:\n{prompt}"


def merge_subclaims(
    client, subclaims, model, prompt, create_merge_prompt=default_merge_prompt
):
    """
    Takes in a list of sub-claims like [{'subclaim': 'Percy Liang is a computer scientist.', 'score': 5.0}, ...] and produces a merged output.
    """
    prompt = create_merge_prompt(subclaims, prompt)
    output = (
        query_model(client, prompt, model, max_tokens=1000, temperature=0)
        if subclaims
        else "Abstain."
    )
    return output
