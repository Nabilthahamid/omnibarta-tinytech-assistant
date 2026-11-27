"""Recording training runs in MLflow: settings, scores per step, final scores, plots and models.

The training scripts send their runs to the MLflow server started by ``docker compose up -d mlflow``
(http://127.0.0.1:5000). ``MLFLOW_TRACKING_URI`` points somewhere else; ``--no-mlflow`` turns it off.
"""

from __future__ import annotations

import argparse
import os
import re
import tempfile
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

DEFAULT_URI = "http://127.0.0.1:5000"


def add_arguments(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("experiment tracking")
    group.add_argument("--run-name", help="name of this run in MLflow")
    group.add_argument("--output", type=Path,
                       help="save the model and reports here instead of replacing the ones the assistant uses")
    group.add_argument("--no-mlflow", action="store_true", help="do not record this run")


def destinations(args: argparse.Namespace, model: Path, reports: Path) -> tuple[Path, Path]:
    """``(model folder, reports folder)``: the defaults, or both inside ``--output``."""
    if args.output is None:
        return model, reports
    return args.output, args.output / "reports"


def tracking_uri() -> str:
    return os.environ.get("MLFLOW_TRACKING_URI") or DEFAULT_URI


def check_server() -> None:
    """Stop with a clear message before hours of training if the server cannot be reached."""
    uri = tracking_uri()
    if not uri.startswith("http"):
        return
    try:
        urllib.request.urlopen(f"{uri.rstrip('/')}/health", timeout=5).close()
    except OSError as error:
        raise SystemExit(f"MLflow is not reachable at {uri} ({error}).\n"
                         "Start it with:  docker compose up -d mlflow\nor train without it: --no-mlflow") from error


def metric_name(text: str) -> str:
    """A metric name MLflow accepts."""
    return re.sub(r"[^\w.\-/]+", "_", str(text).replace("@", "_at_")).strip("_")


def flatten(values: dict, prefix: str = "") -> dict[str, float]:
    """Every number in a nested result, named by its path. Text and lists are left out."""
    found: dict[str, float] = {}
    for name, value in values.items():
        part = metric_name(str(name).replace("/", " "))
        path = f"{prefix}/{part}" if prefix else part
        if isinstance(value, dict):
            found.update(flatten(value, path))
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            found[path] = float(value)
    return found


class Run:
    """One training run. With ``mlflow=None`` every call does nothing."""

    def __init__(self, mlflow=None) -> None:
        self.mlflow = mlflow
        self.history: dict[str, list[tuple[int, float]]] = {}

    def step(self, step: int, values: dict) -> None:
        """Scores during training, for the graphs."""
        found = flatten(values)
        for name, value in found.items():
            self.history.setdefault(name, []).append((step, value))
        if self.mlflow and found:
            self.mlflow.log_metrics({f"training/{k}": v for k, v in found.items()}, step=step)

    def results(self, values: dict) -> None:
        """Final scores."""
        if self.mlflow and (found := flatten(values)):
            self.mlflow.log_metrics(found)

    def files(self, *paths: Path, folder: str) -> None:
        """Models, reports or plots. A directory is stored with everything in it."""
        if not self.mlflow:
            return
        for path in map(Path, paths):
            if path.is_dir():
                self.mlflow.log_artifacts(str(path), artifact_path=f"{folder}/{path.name}")
            elif path.is_file():
                self.mlflow.log_artifact(str(path), artifact_path=folder)

    def _plot(self) -> None:
        """One chart for each score that was recorded at two or more steps."""
        curves = {name: points for name, points in self.history.items() if len(points) > 1}
        if not (self.mlflow and curves):
            return
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        figure, axes = plt.subplots(1, len(curves), figsize=(4.2 * len(curves), 3.4), squeeze=False)
        for axis, (name, points) in zip(axes[0], curves.items()):
            axis.plot(*zip(*points), marker="o", markersize=3)
            axis.set(title=name, xlabel="step")
            axis.grid(alpha=0.3)
        figure.tight_layout()
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "training_curves.png"
            figure.savefig(target, dpi=120)
            self.mlflow.log_artifact(str(target), artifact_path="plots")
        plt.close(figure)


@contextmanager
def training_run(args: argparse.Namespace, experiment: str, params: dict,
                 started: float | None = None) -> Iterator[Run]:
    """Record one MLflow run. ``started`` is when training began (``time.time()``), for scripts that
    record after training; without it the run's duration would show only the time taken to save."""
    if args.no_mlflow:
        yield Run()
        return
    check_server()
    os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")
    import mlflow

    mlflow.set_tracking_uri(tracking_uri())
    mlflow.set_experiment(experiment)
    client = mlflow.MlflowClient()
    experiment_id = client.get_experiment_by_name(experiment).experiment_id
    client.set_experiment_tag(experiment_id, "mlflow.experimentKind", "custom_model_development")
    if started is None:
        active = mlflow.start_run(run_name=args.run_name)
    else:
        from mlflow.tracking.context.registry import resolve_tags

        created = client.create_run(experiment_id, start_time=int(started * 1000), tags=resolve_tags(),
                                    run_name=args.run_name)  # fmt: skip
        active = mlflow.start_run(run_id=created.info.run_id)
    with active:
        mlflow.log_params(params)
        run = Run(mlflow)
        yield run
        run._plot()
