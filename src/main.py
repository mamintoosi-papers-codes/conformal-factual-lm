"""Single-example demonstration of the local/OpenAI-compatible inference path.

Prefer CONFORMAL_THRESHOLD_FILE pointing to a calibrated frequency threshold.
The corresponding JSON provenance sidecar is checked before filtering.
"""
import json
import os

from openai import OpenAI

from src.sayless import get_subclaims, query_model, say_less


def load_threshold(model, endpoint):
    threshold_file = os.environ.get("CONFORMAL_THRESHOLD_FILE")
    if threshold_file:
        metadata_file = os.path.splitext(threshold_file)[0] + ".json"
        if not os.path.isfile(metadata_file):
            raise SystemExit(
                f"Threshold metadata sidecar not found: {metadata_file}. "
                "Recalibrate with the updated repository before using this file."
            )
        with open(metadata_file, encoding="utf-8") as handle:
            metadata = json.load(handle)
        if metadata.get("confidence_method") != "frequency":
            raise SystemExit(
                "The threshold file was not calibrated for frequency-only scoring."
            )
        if metadata.get("model") != model:
            raise SystemExit(
                f"Threshold model is {metadata.get('model')!r}, but inference model "
                f"is {model!r}. Recalibrate or use the matching model."
            )
        if metadata.get("endpoint") != endpoint:
            raise SystemExit(
                "Threshold endpoint does not match LOCAL_OPENAI_BASE_URL. "
                "Recalibrate or use the matching endpoint."
            )
        value = metadata.get("threshold")
        if value is None:
            raise SystemExit("Threshold metadata does not contain a threshold.")
        return float(value)

    value = os.environ.get("CONFORMAL_THRESHOLD")
    if value is None:
        return None
    print(
        "Warning: using a numeric threshold without provenance validation. "
        "Prefer CONFORMAL_THRESHOLD_FILE."
    )
    try:
        return float(value)
    except ValueError as exc:
        raise SystemExit("CONFORMAL_THRESHOLD must be numeric.") from exc


def main():
    api_key = os.environ.get("OAI_KEY", "ollama")
    base_url = os.environ.get("LOCAL_OPENAI_BASE_URL", "http://127.0.0.1:11434/v1")
    client = OpenAI(api_key=api_key, base_url=base_url)
    prompt = os.environ.get("DEMO_PROMPT", "Tell me a paragraph bio of Percy Liang")
    model = os.environ.get("LOCAL_MODEL", "gemma3:27b")

    output = query_model(client, prompt, model)
    print("Original output:\n")
    print(output)

    threshold = load_threshold(model, base_url)
    if threshold is None:
        print(
            "\nFiltering skipped: no calibrated threshold was supplied. "
            "Run the dataset calibration workflow and set CONFORMAL_THRESHOLD_FILE."
        )
        print("\nExtracted subclaims:")
        for claim in get_subclaims(client, output, model):
            print("-", claim["subclaim"], "| model confidence:", claim["gpt-score"])
        return

    filtered, (accepted, all_claims) = say_less(
        client, prompt, model, output, threshold
    )
    print("\nFiltered output (frequency score):\n")
    print(filtered)
    print(f"\nAccepted {len(accepted)} of {len(all_claims)} subclaims.")


if __name__ == "__main__":
    main()
