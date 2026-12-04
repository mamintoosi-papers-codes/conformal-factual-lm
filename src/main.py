"""Single-example demonstration of the local/OpenAI-compatible inference path.

Set CONFORMAL_THRESHOLD only after calibrating the *frequency* score with the
same model and compatible data. Without it, this script prints the model answer
and extracted claims but deliberately does not claim to provide a calibrated
filtered answer.
"""
import os

from openai import OpenAI

from src.sayless import get_subclaims, query_model, say_less


def main():
    api_key = os.environ.get("OAI_KEY", "ollama")
    base_url = os.environ.get("LOCAL_OPENAI_BASE_URL", "http://127.0.0.1:11434/v1")
    client = OpenAI(api_key=api_key, base_url=base_url)
    prompt = os.environ.get("DEMO_PROMPT", "Tell me a paragraph bio of Percy Liang")
    model = os.environ.get("LOCAL_MODEL", "gemma3:27b")

    output = query_model(client, prompt, model)
    print("Original output:\n")
    print(output)

    threshold_text = os.environ.get("CONFORMAL_THRESHOLD")
    if threshold_text is None:
        print(
            "\nFiltering skipped: CONFORMAL_THRESHOLD is not set. "
            "Run the dataset calibration workflow first; do not reuse a threshold "
            "from a different score method or model."
        )
        print("\nExtracted subclaims:")
        for claim in get_subclaims(client, output, model):
            print("-", claim["subclaim"], "| model confidence:", claim["gpt-score"])
        return

    try:
        threshold = float(threshold_text)
    except ValueError as exc:
        raise SystemExit("CONFORMAL_THRESHOLD must be a numeric value.") from exc

    filtered, (accepted, all_claims) = say_less(
        client, prompt, model, output, threshold
    )
    print("\nFiltered output (frequency score):\n")
    print(filtered)
    print(f"\nAccepted {len(accepted)} of {len(all_claims)} subclaims.")


if __name__ == "__main__":
    main()
