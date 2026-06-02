"""
rivertemp CLI

Author: Tej Sai Kakumanu
Affiliation: University of Massachusetts Dartmouth
Date: 2026-06-02

Description:
This script defines the command-line interface (CLI) for the rivertemp package using Typer. 
It exposes commands to train machine learning models (MLP and Physics-Informed Neural Networks) 
and to run predictions over a 24-hour horizon. It handles argument parsing, configures the 
model directory structure, and dispatches tasks to the underlying core engine and nn_models classes.

Usage:
  rivertemp --help
  rivertemp train mlp --help
  rivertemp train pinn --help
  rivertemp predict run --help
"""

import os
import sys
from pathlib import Path
from typing import Optional, List
from enum import Enum

import typer
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich import print as rprint
import numpy as np

# Determine default workspace directory relative to this file
_CLI_ROOT = Path(__file__).parent.parent.parent.resolve()
_WORKSPACE = _CLI_ROOT / "workspace"
_DEFAULT_OBS_DIR = str(_WORKSPACE / "obs")
_DEFAULT_MODELS_DIR = str(_WORKSPACE / "models")
_DEFAULT_OUTPUT_DIR = str(_WORKSPACE / "output")
_DEFAULT_NETCDF_DIR = str(_WORKSPACE / "netcdf")

console = Console()

# ==============================================================================
# App & Sub-App definitions
# ==============================================================================

app = typer.Typer(
    name="rivertemp",
    help="[bold green]RiverTemp CLI[/bold green] — River water temperature modeling (MLP, PINN, EQUATIONS).",
    rich_markup_mode="rich",
    no_args_is_help=True,
    pretty_exceptions_enable=False,
)

train_app = typer.Typer(
    help="Commands for training MLP and PINN models.",
    no_args_is_help=True
)
predict_app = typer.Typer(
    help="Commands for generating predictions and timeseries plots.",
    no_args_is_help=True
)

app.add_typer(train_app, name="train")
app.add_typer(predict_app, name="predict")

class ModelType(str, Enum):
    mlp = "MLP"
    pinn = "PINN"
    pinn_tuned = "PINN_Tuned"
    equations = "EQUATIONS"
    equations_tuned = "EQUATIONS_Tuned"


class PredictionMode(str, Enum):
    stitched = "stitched"
    truestep = "truestep"


# ==============================================================================
# train mlp
# ==============================================================================

def _build_structured_save_path(base_dir, data_file, model_type, epochs, physics_weight=None, tune=False):
    """Constructs the nested saving structure used by predict run."""
    import os
    fname = os.path.basename(data_file)
    river_alias = fname.replace(".dat", "")
    RIVER_MAP = {
        '01072870': 'Isinglass',
        '01073319': 'Lamprey',
        '010642505': 'Saco'
    }
    for sid, alias in RIVER_MAP.items():
        if sid in fname:
            river_alias = alias
            break

    h_str = "Day"
    m_str = "MLP" if model_type == "MLP" else "PINN"
    
    if m_str == "MLP":
        return os.path.join(base_dir, h_str, "MLP", f"{epochs}epochs", f"{river_alias} model")
    else:
        sub_folder = "Tuned" if tune else "Untuned"
        return os.path.join(base_dir, h_str, "PINN", f"Weight_{physics_weight}", sub_folder, f"{epochs}epochs", f"{river_alias} model")

@train_app.command("mlp")
def train_mlp(
    data_file: str = typer.Option(..., "--data-file", "-d", help="Path to training .dat file."),
    epochs: int = typer.Option(20000, "--epochs", "-e", help="Number of training epochs."),
    lr: float = typer.Option(1e-4, "--lr", help="Learning rate."),
    output_dir: str = typer.Option(_DEFAULT_MODELS_DIR, "--output-dir", "-o", help="Where to save the model checkpoint."),

):
    """
    Train an MLP model on the given .dat file. Prints RMSE stats after training.
    """
    from rivertemp.core.nn_models import RiverTempNN24NoMonth

    structured_dir = _build_structured_save_path(output_dir, data_file, "MLP", epochs)
    os.makedirs(structured_dir, exist_ok=True)
    console.print(Panel(f"[bold]Training MLP (24h)[/bold]\nData: {data_file}\nEpochs: {epochs}  LR: {lr}\nOutput: {structured_dir}", style="cyan"))

    model = RiverTempNN24NoMonth(
        data_file=data_file, lr=lr, epochs=epochs,
        PINN_weight=0.0,
        skip_units=True, output_dir=structured_dir, use_timestamp=False
    )
    result = model.run(use_tuning=False, show_plots=False)

    _print_training_results(result, "24h", "MLP")


# ==============================================================================
# train pinn
# ==============================================================================

@train_app.command("pinn")
def train_pinn(
    data_file: str = typer.Option(..., "--data-file", "-d", help="Path to training .dat file."),
    epochs: int = typer.Option(20000, "--epochs", "-e", help="Number of training epochs."),
    lr: float = typer.Option(1e-4, "--lr", help="Learning rate."),
    physics_weight: float = typer.Option(0.1, "--physics-weight", "-w", help="Physics loss weight (lambda)."),
    tune: bool = typer.Option(False, "--tune/--no-tune", help="Run parameter tuning mode (NetDisc2/NetTune)."),
    output_dir: str = typer.Option(_DEFAULT_MODELS_DIR, "--output-dir", "-o", help="Where to save the model checkpoint."),

):
    """
    Train a Physics-Informed Neural Network (PINN) on the given .dat file.
    """
    from rivertemp.core.nn_models import RiverTempNN24NoMonth

    net_type = "ParTuning" if tune else "Hour"
    structured_dir = _build_structured_save_path(output_dir, data_file, "PINN", epochs, physics_weight, tune)
    os.makedirs(structured_dir, exist_ok=True)
    
    console.print(Panel(f"[bold]Training PINN (24h)[/bold]\nNetwork: {net_type}  Physics weight: {physics_weight}\nData: {data_file}\nEpochs: {epochs}  LR: {lr}\nOutput: {structured_dir}", style="cyan"))

    model = RiverTempNN24NoMonth(
        data_file=data_file, lr=lr, epochs=epochs,
        PINN_weight=physics_weight,
        skip_units=True, output_dir=structured_dir, use_timestamp=False
    )
    result = model.run(use_tuning=tune, show_plots=False)

    _print_training_results(result, "24h", "PINN")


def _print_training_results(result: dict, horizon: str, model_type: str):
    """Formats and prints training results as a rich table."""
    if not result:
        console.print("[yellow]No results returned.[/yellow]")
        return

    table = Table(title=f"Training Results — {model_type} ({horizon})", show_header=True, header_style="bold cyan")
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right")

    for k, v in result.items():
        if k == 'model_save_path':
            table.add_row("Model saved to", str(v))
        elif isinstance(v, float):
            table.add_row(k.replace('_', ' ').title(), f"{v:.4f} °C")
        elif isinstance(v, int):
            table.add_row(k.replace('_', ' ').title(), str(v))

    console.print(table)


# ==============================================================================
# predict run
# ==============================================================================

@predict_app.command("run")
def predict_run(
    data_file: str = typer.Option(..., "--data-file", "-d", help="Path to .dat input file."),
    model_type: ModelType = typer.Option(..., "--model-type", "-m", help="Model to use (MLP, PINN, PINN_Tuned, EQUATIONS, EQUATIONS_Tuned)."),
    model_path: Optional[str] = typer.Option(None, "--model-path", "-p", help="Path to the trained .pt model file (required for neural networks)."),
    start_date: Optional[str] = typer.Option(None, "--start-date", help="Start date for prediction YYYY-MM-DD_HH."),
    hours: int = typer.Option(96, "--hours", help="Prediction window in hours."),
    output_dir: str = typer.Option(_DEFAULT_OUTPUT_DIR, "--output-dir", "-o", help="Where to save plots and CSV summaries."),
):
    """
    Generate predictions and timeseries plots for a river station.
    Supports continuous stitched (autoregressive) forecasting.
    """
    if model_type.value not in ["EQUATIONS", "EQUATIONS_Tuned"] and not model_path:
        console.print("[red]Error: --model-path is required for neural network models.[/red]")
        raise typer.Exit(1)

    os.makedirs(output_dir, exist_ok=True)

    console.print(Panel(
        f"[bold]Predict Run[/bold]\n"
        f"Data: {data_file}\n"
        f"Model: {model_type.value}\n"
        f"Path: {model_path or 'N/A'}\n"
        f"Window: {hours}h  Start: {start_date or 'auto'}\n"
        f"Output: {output_dir}",
        style="cyan"
    ))

    from rivertemp.engine.engine_24h import run_24h_analysis

    results = run_24h_analysis(
        data_file=data_file,
        model_type=model_type.value,
        model_path=model_path,
        output_dir=output_dir,
        start_date=start_date,
        requested_hours=hours,
    )

    # Print Results Table
    if results:
        table = Table(title=f"Results Summary — 24h {model_type.value}", show_header=True, header_style="bold cyan")
        table.add_column("Metric", style="bold")
        table.add_column("Value", justify="right")

        for k, v in results.items():
            if v is not None and not (isinstance(v, float) and v != v):  # Not NaN
                table.add_row(k, f"{v:.4f} °C")
                
        table.add_row("Summary CSV", f"{output_dir}/timeseries_24h_summary.csv")
        console.print(table)
    else:
        console.print("[yellow]No results returned. Check model paths and data file.[/yellow]")

    console.print(f"\nOutputs saved to: [green]{output_dir}[/green]")

def version_callback(value: bool):
    if value:
        from rivertemp import __version__
        console.print(f"rivertemp-cli version [bold cyan]{__version__}[/bold cyan]")
        raise typer.Exit()


@app.callback()
def main_callback(
    version: bool = typer.Option(
        None, "--version", callback=version_callback, is_eager=True,
        help="Print the version and exit."
    )
):
    """
    [bold green]rivertemp[/bold green] — Consumer CLI for river water temperature modeling.
    """
    pass


if __name__ == "__main__":
    app()
