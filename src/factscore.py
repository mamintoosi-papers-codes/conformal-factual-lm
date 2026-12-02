import io
import os

from openai import OpenAI
import numpy as np

from src.calibrate_thresh import analyze_dataset

if __name__ == "__main__":
    MODEL = os.environ.get("LOCAL_MODEL", "gemma3:27b")
    REQUIRED_FRAC_CORRECT = 0.96
    BREAKDOWN_PROMPT = "Please breakdown the following input into a set of small, independent claims, and return the output as a jsonl, where each line is {subclaim:[CLAIM], gpt-score:[CONF]}.\n The confidence score [CONF] should represent your confidence in the claim, where a 1 is obvious facts and results like 'The earth is round' and '1+1=2'. A 0 is for claims that are very obscure or difficult for anyone to know, like the birthdays of non-notable people. The input is: "

    ALPHA = 0.2
    CONFIDENCE_METHOD = "optimal"

    ALPHAS = np.arange(0.05, 0.80, 0.05)
    CONFIDENCE_METHODS_RAW = [
        "random",
        "baseline",
        "gpt",
        "frequency",
        #    "frequency+gpt",
        "optimal",
    ]
    CONFIDENCE_METHODS_RANKING = [
        "random-ranking",
        "baseline-ranking",
        "gpt-ranking",
        "frequency-ranking",
        #    "frequency+gpt-ranking",
        "optimal-ranking",
    ]

    # OpenAI-compatible client: defaults to the local Ollama server so no paid
    # API is required. Set OAI_KEY / LOCAL_OPENAI_BASE_URL to override.
    OAI_KEY = os.environ.get("OAI_KEY", "ollama")
    BASE_URL = os.environ.get("LOCAL_OPENAI_BASE_URL", "http://127.0.0.1:11434/v1")
    OPENAI_CLIENT = OpenAI(api_key=OAI_KEY, base_url=BASE_URL)

    # Load names from Factscore dataset.
    with io.open("data/factscore_names.txt", "r") as fopen:
        factscore_names = fopen.readlines()[:]

    dataset_prefix = "factscore"
    analyze_dataset(
        dataset_prefix,
        factscore_names,
        OPENAI_CLIENT,
        MODEL,
        BREAKDOWN_PROMPT,
        CONFIDENCE_METHOD,
        CONFIDENCE_METHODS_RAW,
        CONFIDENCE_METHODS_RANKING,
        ALPHA,
        ALPHAS,
        REQUIRED_FRAC_CORRECT,
        merge=False,
        compute_single_threshold=True,
        create_plots=True,
        create_histogram=False,
        calib=False,
    )
