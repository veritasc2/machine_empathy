"""Ilumina CLI entry point.

Usage:
    ilumina analyze <stimulus> [--emotions anger,sadness,fear] [--output report.json] [--visualize]
"""

from __future__ import annotations

import logging
import sys

import click


def _setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


@click.group()
@click.version_option(package_name="ilumina")
def cli():
    """Ilumina: Detect emotional manipulation in media using predicted brain activity."""
    pass


@cli.command()
@click.argument("stimulus", type=click.Path(exists=True))
@click.option(
    "--emotions",
    "-e",
    default=None,
    help="Comma-separated list of emotions to test (default: all).",
)
@click.option(
    "--output",
    "-o",
    default=None,
    type=click.Path(),
    help="Save report to JSON file.",
)
@click.option(
    "--visualize",
    is_flag=True,
    default=False,
    help="Generate brain visualization plots.",
)
@click.option(
    "--baseline-dir",
    default=None,
    type=click.Path(exists=True),
    help="Directory containing baseline distributions.",
)
@click.option(
    "--cache-dir",
    default=None,
    type=click.Path(),
    help="Directory for model and prediction cache.",
)
@click.option(
    "--device",
    default=None,
    type=click.Choice(["cuda", "mps", "cpu"]),
    help="Device for TRIBE v2 inference.",
)
@click.option(
    "--method",
    default="zscore",
    type=click.Choice(["zscore", "permutation"]),
    help="Statistical test method.",
)
@click.option("--verbose", "-v", is_flag=True, help="Enable verbose logging.")
def analyze(
    stimulus: str,
    emotions: str | None,
    output: str | None,
    visualize: bool,
    baseline_dir: str | None,
    cache_dir: str | None,
    device: str | None,
    method: str,
    verbose: bool,
):
    """Analyze a stimulus for emotional manipulation.

    STIMULUS is the path to a video, audio, text, or image file.
    """
    _setup_logging(verbose)

    from ilumina.pipeline import analyze as run_analyze
    from ilumina.reporting.report import print_report

    # Parse emotions
    emotion_list = None
    if emotions:
        emotion_list = [e.strip() for e in emotions.split(",")]

    # Run analysis
    report = run_analyze(
        stimulus_path=stimulus,
        emotions=emotion_list,
        baseline_dir=baseline_dir,
        cache_dir=cache_dir,
        device=device,
        test_method=method,
    )

    # Print to terminal
    print_report(report)

    # Save JSON
    if output:
        report.save_json(output)
        click.echo(f"\nReport saved to: {output}")

    # Visualization
    if visualize:
        from ilumina.reporting.visualization import (
            plot_brain_predictions,
            plot_emotion_timeseries,
        )
        from pathlib import Path

        vis_dir = Path(stimulus).parent / "ilumina_output"
        vis_dir.mkdir(exist_ok=True)

        click.echo(f"\nGenerating visualizations in '{vis_dir}'...")

        # Brain activity plot (requires prediction data - re-predict or cache)
        plot_emotion_timeseries(
            report.emotion_scores,
            output_path=vis_dir / "emotion_timeseries.png",
        )
        click.echo(f"  Emotion timeseries: {vis_dir / 'emotion_timeseries.png'}")


@cli.command()
def emotions():
    """List available emotions and their brain region mappings."""
    from rich.console import Console
    from rich.table import Table

    from ilumina.emotions.definitions import EMOTION_REGISTRY

    console = Console()
    table = Table(title="Available Emotions", show_lines=True)
    table.add_column("Name", style="bold")
    table.add_column("Display Name")
    table.add_column("Valence")
    table.add_column("Arousal")
    table.add_column("Primary Regions")
    table.add_column("Secondary Regions")

    for emotion in EMOTION_REGISTRY.values():
        primary = [r.region for r in emotion.regions if r.weight >= 1.0]
        secondary = [r.region for r in emotion.regions if r.weight < 1.0]
        table.add_row(
            emotion.name,
            emotion.display_name,
            emotion.valence,
            emotion.arousal,
            "\n".join(primary),
            "\n".join(secondary) if secondary else "-",
        )

    console.print(table)


if __name__ == "__main__":
    cli()
