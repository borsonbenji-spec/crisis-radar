"""Command-line interface: ``radar fetch|build|train|backtest|predict|report``."""

from __future__ import annotations

import typer

from crisis_radar import __version__

app = typer.Typer(
    help="Crisis Radar: calibrated probabilities of crashes, recessions and crises "
    "over the next 6-12 months. Research tool, not investment advice.",
    no_args_is_help=True,
)


def _not_yet(phase: int) -> None:
    typer.echo(f"Not implemented yet (planned for Phase {phase}; see PLAN.md).", err=True)
    raise typer.Exit(code=2)


@app.callback()
def main(
    version: bool = typer.Option(False, "--version", help="Show version and exit."),
) -> None:
    """Crisis Radar CLI."""
    if version:
        typer.echo(__version__)
        raise typer.Exit()


@app.command()
def fetch() -> None:
    """Download raw series into data/raw/ (cached parquet)."""
    _not_yet(1)


@app.command()
def build() -> None:
    """Build the point-in-time feature matrix into data/processed/."""
    _not_yet(3)


@app.command()
def train() -> None:
    """Fit models on the training window."""
    _not_yet(5)


@app.command()
def backtest(model: str = typer.Option("yield_curve_probit", help="Model name.")) -> None:
    """Run the walk-forward backtest with purging and embargo."""
    _not_yet(4)


@app.command()
def predict() -> None:
    """Produce current calibrated probabilities."""
    _not_yet(5)


@app.command()
def report() -> None:
    """Write the HTML/markdown report."""
    _not_yet(6)


if __name__ == "__main__":
    app()
