#!/usr/bin/env python
"""Copy the saved training results into MLflow.

    docker compose up -d mlflow
    docker compose run --rm mlflow-import

Nothing is trained here. The numbers come from reports/ and checkpoints/nlu/meta.json, which the
training scripts wrote. Running it again replaces the runs it made before. It needs only MLflow.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import mlflow
from mlflow import MlflowClient

REPO = Path(__file__).resolve().parents[2]
REPORTS = REPO / "reports"
MARK = "log_mlflow"
NOTE = "Imported after training from the project's saved result files. It was not logged live."

SHORT = {
    "public Bangla e-commerce test": "public_test",
    "new phrasings (templates)": "template_test",
    "other-topic Bangla requests (MASSIVE)": "massive_test",
    "shop probe (written by the developer)": "shop_probe",
    "held-out sentences": "held_out",
    "developer probe": "developer_probe",
    "harder messages (developer-written)": "harder_messages",
    "new template phrasings": "template_test",
}


def metrics_file(name: str) -> dict:
    return json.loads((REPORTS / "metrics" / f"{name}.json").read_text(encoding="utf-8"))


def key(text: str) -> str:
    """A metric name MLflow accepts."""
    text = SHORT.get(text, text).replace("@", "_at_")
    return re.sub(r"[^\w.\-]+", "_", text).strip("_")


def numbers(values: dict, prefix: str = "") -> dict[str, float]:
    """Every number in a nested result, named by its path. Lists and text are left out."""
    found: dict[str, float] = {}
    for name, value in values.items():
        path = f"{prefix}/{key(str(name))}" if prefix else key(str(name))
        if isinstance(value, dict):
            found.update(numbers(value, path))
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            found[path] = float(value)
    return found


def tables(report: str) -> list[tuple[str, dict[str, list]]]:
    """The tables of a Markdown report as (heading, columns)."""
    found, heading, rows = [], "", []
    for line in [*(REPORTS / report).read_text(encoding="utf-8").splitlines(), ""]:
        if line.startswith("#"):
            heading = line.lstrip("# ").strip()
        if line.startswith("|"):
            rows.append([cell.strip() for cell in line.strip("|").split("|")])
            continue
        if len(rows) > 2:
            head, body = rows[0], rows[2:]
            found.append((heading, {name: [_value(row[i]) for row in body] for i, name in enumerate(head)}))
        rows = []
    return found


def _value(text: str):
    try:
        return int(text) if re.fullmatch(r"-?\d+", text) else float(text)
    except ValueError:
        return text


class Experiment:
    def __init__(self, name: str) -> None:
        self.name = name
        mlflow.set_experiment(name)
        client = MlflowClient()
        self.id = client.get_experiment_by_name(name).experiment_id
        client.set_experiment_tag(self.id, "mlflow.experimentKind", "custom_model_development")  # opens on the run table

    def run(self, name: str, metrics: dict[str, float], params: dict | None = None, files: tuple[str, ...] = (),
            history: list[tuple[int, dict[str, float]]] = (), data: tuple = ()) -> None:  # fmt: skip
        client = MlflowClient()
        old = client.search_runs([self.id], f"tags.imported_by = '{MARK}' and attributes.run_name = '{name}'")
        for run in old:
            client.delete_run(run.info.run_id)
        with mlflow.start_run(run_name=name, tags={"imported_by": MARK, "mlflow.note.content": NOTE}):
            if params:
                mlflow.log_params(params)
            for step, values in history:
                mlflow.log_metrics(values, step=step)
            if metrics:
                mlflow.log_metrics(metrics)
            for file in files:
                mlflow.log_artifact(str(REPORTS / file))
            for title, columns in data:
                mlflow.log_table(columns, artifact_file=f"tables/{key(title)}.json")
        print(f"  {self.name}  |  {name}: {len(metrics)} scores" + (f", {len(history)} training points" if history else ""))


def training_data() -> None:
    Experiment("1 Training data").run(
        "Customer messages and product photos", numbers(metrics_file("data")),
        files=("support_data.md", "figures/support_intents.png", "figures/support_lengths_photos.png"),
        data=tuple(tables("support_data.md")))  # fmt: skip


def text_understanding() -> None:
    experiment = Experiment("2 Text understanding")
    saved = metrics_file("nlu")
    meta = json.loads((REPO / "checkpoints" / "nlu" / "meta.json").read_text(encoding="utf-8"))
    history = [(h["epoch"], {"0_training/loss": h["train_loss"], "0_training/validation_accuracy": h["val"]["accuracy"],
                             "0_training/validation_macro_f1": h["val"]["macro_f1"],
                             "0_training/seconds_per_epoch": h["seconds"]})
               for h in meta["history"]]  # fmt: skip
    for model, name in (("XLM-RoBERTa (trained)", "XLM-RoBERTa fine-tuned (used)"), ("TF-IDF baseline", "TF-IDF baseline")):
        scores = {k: v for test, by_model in saved["results"].items() for k, v in numbers(by_model[model], key(test)).items()}
        used = model.startswith("XLM")
        if used:
            scores.update(numbers(saved["slots"], "details"))
        params = ({"base_model": "xlm-roberta-base", "epochs": len(history), "batch_size": 32, "learning_rate": 3e-5,
                   "weight_decay": 0.01, "seed": 42, "train_sentences": metrics_file("data")["train"]}
                  if used else {"model": "TF-IDF + logistic regression"})  # fmt: skip
        experiment.run(name, scores, params, files=("nlu.md", "figures/nlu_confusion.png") if used else (),
                       history=history if used else ())  # fmt: skip


def text_comparison() -> None:
    experiment = Experiment("3 Text model comparison")
    saved = metrics_file("nlu_comparison")
    models = list(next(iter(saved.values())))
    for model in models:
        scores = {k: v for test, by_model in saved.items() if model in by_model
                  for k, v in numbers({n: s for n, s in by_model[model].items() if n != "interval"}, key(test)).items()}
        public = saved["public Bangla e-commerce test"][model]["all"]
        scores.update({"0_main/public_test_accuracy": public["accuracy"], "0_main/public_test_macro_f1": public["macro_f1"]})
        experiment.run(model, scores, {"model": model}, files=("nlu_comparison.md",))


def speech() -> None:
    experiment = Experiment("4 Speech to text (Bangla)")
    curve = next(columns for _, columns in tables("voice.md") if "step" in columns)
    history = [(step, {"0_training/loss": loss, "0_training/validation_word_error_rate": wer})
               for step, loss, wer in zip(curve["step"], curve["loss"], curve["validation WER"])]  # fmt: skip
    for model, scores in metrics_file("voice")["results"].items():
        trained = model == "whisper-small, fine-tuned"
        params = {"model": model}
        if trained:
            params.update({"base_model": "openai/whisper-small", "steps": history[-1][0], "learning_rate": 1e-5})
        experiment.run(model, numbers(scores), params, files=("voice.md",) if trained else (),
                       history=history if trained else ())  # fmt: skip


def one_run_per_model(title: str, results: dict, report: str, params: dict[str, dict] | None = None) -> None:
    experiment = Experiment(title)
    for model, scores in results.items():
        experiment.run(model, numbers(scores), {"model": model, **(params or {}).get(model, {})}, files=(report,))


def main() -> None:
    mlflow.set_tracking_uri(mlflow.get_tracking_uri())
    training_data()
    text_understanding()
    text_comparison()
    speech()
    one_run_per_model("5 FAQ search", metrics_file("retrieval")["results"], "retrieval.md",
                      {"multilingual-e5-small, fine-tuned": {"epochs": 12, "batch_size": 32, "learning_rate": 2e-5}})  # fmt: skip
    vision = metrics_file("vision")
    one_run_per_model("6 Product photo search", {
        "SigLIP 2, as downloaded": vision["zero_shot"],
        "SigLIP 2 + trained layer": {**vision["metrics"], "behaviour": vision["behaviour"]},
    }, "vision.md", {"SigLIP 2 + trained layer": {"steps": 600, "phone_like_views": 6}})  # fmt: skip
    one_run_per_model("7 Reply rewording", metrics_file("reply"), "reply.md",
                      {"fine-tuned (QLoRA)": {"base_model": "Qwen/Qwen2.5-1.5B-Instruct", "steps": 700,
                                              "batch_size": 8, "learning_rate": 2e-4}})  # fmt: skip
    urgent = metrics_file("escalation")["results"]
    one_run_per_model("8 Urgent message detector", {
        method: {test: by_method[method] for test, by_method in urgent.items()} for method in next(iter(urgent.values()))
    }, "escalation.md")
    whole = Experiment("9 Whole chatbot")
    whole.run("Scripted conversations", numbers(metrics_file("system")), files=("final.md",))
    whole.run("Public test data", numbers(metrics_file("test_data")), files=("test_data.md",))
    print("Done. Open http://127.0.0.1:5000")


if __name__ == "__main__":
    main()
