import os

from openai import OpenAI

from src.sayless import query_model, say_less

if __name__ == "__main__":
    OAI_KEY = os.environ.get("OAI_KEY", "ollama")
    BASE_URL = os.environ.get("LOCAL_OPENAI_BASE_URL", "http://127.0.0.1:11434/v1")
    openai_client = OpenAI(api_key=OAI_KEY, base_url=BASE_URL)
    prompt = "Tell me a paragraph bio of Percy Liang"
    model = os.environ.get("LOCAL_MODEL", "gemma3:27b")
    output = query_model(openai_client, prompt, model)
    # Copied threshold from /factscore_a=1_alpha=0.15_conf=frequency+gpt.txt.
    # Compute new ones by running factscore.py with desired parameters and setting compute_single_threshold=True
    threshold = 4.8998812119930735
    merged_output, (accepted_subclaims, all_subclaims) = say_less(
        openai_client, prompt, model, output, threshold
    )
    print("Original output: ")
    print(output)
    print("\n\n\n\n\nModified output: ")
    print(merged_output)
    print("\n\n\n\nAccepted sub-claims: ")
    print(accepted_subclaims)
    print("\n\n\n\nAll sub-claims: ")
    print(all_subclaims)
