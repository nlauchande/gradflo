"""LLM template: a prompted task, traced and scored.

Task: route a customer support ticket to one of four teams. A prompt asks a
model for the category, and a small labelled set (`tickets.csv`) measures how
often it is right. Every model call is traced in MLflow, and every evaluation
is a run, so you can compare prompts and models the same way you compare
trained models.

Works with any OpenAI-compatible endpoint. The default is a local Ollama:

    ollama pull llama3.2
    python evaluate.py
    python evaluate.py --prompt detailed

For a hosted API set LLM_BASE_URL, LLM_API_KEY and LLM_MODEL (see
`.env.example`). Needs the openai library, which a project created from this
template already has.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import mlflow
import openai
import pandas as pd

EXPERIMENT = "gradflo-llm"
LABELS = ["billing", "technical", "account", "shipping"]
DATA = Path(__file__).with_name("tickets.csv")

PROMPTS = {
    "basic": (
        "Classify the customer support ticket into exactly one category: "
        "billing, technical, account or shipping. Reply with the category only."
    ),
    "detailed": (
        "You route customer support tickets to the right team. Categories:\n"
        "- billing: charges, refunds, invoices, prices, payment methods\n"
        "- technical: bugs, errors, crashes, slow or broken features\n"
        "- account: login, password, profile, security, team members, deletion\n"
        "- shipping: delivery, tracking, damaged or wrong physical items\n"
        "Reply with one word, the category, in lower case."
    ),
}


def settings() -> dict[str, str]:
    return {
        "base_url": os.environ.get("LLM_BASE_URL", "http://localhost:11434/v1"),
        "api_key": os.environ.get("LLM_API_KEY", "ollama"),  # Ollama ignores the key
        "model": os.environ.get("LLM_MODEL", "llama3.2"),
    }


def make_client() -> openai.OpenAI:
    config = settings()
    return openai.OpenAI(base_url=config["base_url"], api_key=config["api_key"])


def classify(ticket: str, *, prompt: str = "basic", model: str | None = None,
             client: openai.OpenAI | None = None) -> str:
    """Ask the model for a category. Returns 'unknown' if the reply names none."""
    client = client or make_client()
    response = client.chat.completions.create(
        model=model or settings()["model"],
        temperature=0,
        messages=[
            {"role": "system", "content": PROMPTS[prompt]},
            {"role": "user", "content": ticket},
        ],
    )
    reply = (response.choices[0].message.content or "").lower()
    named = [label for label in LABELS if label in reply]
    return named[0] if len(named) == 1 else "unknown"


def evaluate(prompt: str = "basic", *, model: str | None = None, limit: int | None = None,
             run_name: str | None = None) -> str:
    """Score a prompt on the labelled tickets, log it to MLflow, return the run ID."""
    config = settings()
    model = model or config["model"]
    tickets = pd.read_csv(DATA).head(limit)
    client = make_client()

    mlflow.set_experiment(EXPERIMENT)
    mlflow.openai.autolog()  # one trace per model call, attached to the run
    with mlflow.start_run(run_name=run_name or f"{model} / {prompt}") as run:
        mlflow.log_params({"model": model, "prompt": prompt, "base_url": config["base_url"],
                           "tickets": len(tickets)})
        mlflow.log_text(PROMPTS[prompt], "prompt.txt")

        started = time.perf_counter()
        tickets["predicted"] = [
            classify(text, prompt=prompt, model=model, client=client) for text in tickets["text"]
        ]
        seconds = time.perf_counter() - started
        tickets["correct"] = tickets["predicted"] == tickets["label"]

        metrics = {
            "accuracy": float(tickets["correct"].mean()),
            "unknown_rate": float((tickets["predicted"] == "unknown").mean()),
            "seconds_per_ticket": seconds / len(tickets),
        }
        mlflow.log_metrics(metrics)
        mlflow.log_table(tickets, "predictions.json")

    print(f"{model} / {prompt}: " + ", ".join(f"{k}={v:.3f}" for k, v in metrics.items()))
    return run.info.run_id


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--prompt", choices=sorted(PROMPTS), default="basic")
    parser.add_argument("--model", default=None, help="defaults to LLM_MODEL or llama3.2")
    parser.add_argument("--limit", type=int, default=None, help="use only the first N tickets")
    args = parser.parse_args()
    try:
        run_id = evaluate(args.prompt, model=args.model, limit=args.limit)
    except openai.APIConnectionError:
        sys.exit(
            f"Could not reach a model at {settings()['base_url']}.\n"
            "Start Ollama and pull a model (`ollama pull llama3.2`), or point "
            "LLM_BASE_URL, LLM_API_KEY and LLM_MODEL at a hosted API."
        )
    print(f"MLflow run: {run_id}")


if __name__ == "__main__":
    main()
