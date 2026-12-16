"""Command-line interface: ``radar fetch|build|train|backtest|predict|report``."""

from __future__ import annotations

from typing import Annotated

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
def fetch(
    source: Annotated[
        list[str] | None, typer.Option("--source", "-s", help="Only these sources.")
    ] = None,
    refresh: Annotated[bool, typer.Option(help="Re-download even if cached.")] = False,
) -> None:
    """Download raw series into data/raw/ (cached parquet; cached files are skipped)."""
    from crisis_radar import config
    from crisis_radar.data import run as fetch_run
    from crisis_radar.store import RawStore

    store = RawStore.default()
    cfg = config.load("sources")
    results = fetch_run.run(cfg, store, sources=source or fetch_run.SOURCES, refresh=refresh)
    for r in results:
        line = f"{r.status:7} {r.source:10} {r.series_id:22} rows={r.rows}"
        typer.echo(line + (f"  {r.error}" if r.error else ""))
    failed = [r for r in results if r.status == "failed"]
    cov = fetch_run.coverage(store, cfg["countries"])
    typer.echo(
        f"\n{len(results) - len(failed)}/{len(results)} series available, {len(failed)} failed; "
        f"{cov['files']} cached files; {len(cov['countries'])} countries in country panels."
    )
    if failed:
        raise typer.Exit(code=1)


@app.command()
def build() -> None:
    """Build targets (Phase 2) into data/processed/ and the event report into reports/."""
    from crisis_radar import config
    from crisis_radar.store import RawStore
    from crisis_radar.targets import build as targets

    ts = targets.build(RawStore.default(), config.load("targets"))
    paths = targets.write(ts, config.data_dir() / "processed", config.PROJECT_ROOT / "reports")
    typer.echo(targets.summary(ts).to_string())
    for p in paths:
        typer.echo(f"wrote {p}")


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
