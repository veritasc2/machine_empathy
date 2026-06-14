"""Structured report generation for Ilumina analysis results.

Produces both Rich terminal output and JSON-serializable reports.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

from ilumina.emotions.scorer import EmotionScore
from ilumina.stats.testing import SignificanceResult
from ilumina.tribe.wrapper import PredictionResult

logger = logging.getLogger(__name__)


@dataclass
class EmotionReport:
    """Complete analysis report for a stimulus."""

    stimulus_path: str
    modality: str
    duration_seconds: float
    n_timesteps: int
    n_vertices: int
    emotion_scores: list[EmotionScore]
    significance_results: list[SignificanceResult] | None
    model_id: str = "facebook/tribev2"

    def to_dict(self) -> dict:
        """Full JSON-serializable representation."""
        return {
            "stimulus": {
                "path": self.stimulus_path,
                "modality": self.modality,
                "duration_seconds": self.duration_seconds,
                "n_timesteps": self.n_timesteps,
                "n_vertices": self.n_vertices,
            },
            "model_id": self.model_id,
            "emotion_scores": [es.to_dict() for es in self.emotion_scores],
            "significance": (
                [sr.to_dict() for sr in self.significance_results]
                if self.significance_results
                else None
            ),
        }

    def to_json(self, indent: int = 2) -> str:
        """Serialize to JSON string."""
        return json.dumps(self.to_dict(), indent=indent)

    def save_json(self, path: str | Path) -> None:
        """Save report to a JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json())
        logger.info("Report saved to '%s'", path)


def print_report(report: EmotionReport) -> None:
    """Print a formatted report to the terminal using Rich."""
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table

    console = Console()

    # Header
    console.print()
    console.print(
        Panel.fit(
            "[bold]Ilumina Emotion Analysis Report[/bold]",
            border_style="bright_blue",
        )
    )
    console.print()

    # Stimulus info
    console.print(f"  [bold]Stimulus:[/bold]  {report.stimulus_path}")
    console.print(
        f"  [bold]Duration:[/bold]  {report.duration_seconds:.1f}s  |  "
        f"[bold]Modality:[/bold]  {report.modality}  |  "
        f"[bold]Model:[/bold]  {report.model_id}"
    )
    console.print()

    # Emotion scores table
    if report.significance_results:
        table = Table(title="Emotion Significance Analysis", show_lines=True)
        table.add_column("Emotion", style="bold")
        table.add_column("Mean Score", justify="right")
        table.add_column("Peak", justify="right")
        table.add_column("Z-score", justify="right")
        table.add_column("p-value (FDR)", justify="right")
        table.add_column("Significant?", justify="center")

        for sr in report.significance_results:
            p_display = sr.p_value_fdr if sr.p_value_fdr is not None else sr.p_value
            stars = ""
            if p_display < 0.001:
                stars = " ***"
            elif p_display < 0.01:
                stars = " **"
            elif p_display < 0.05:
                stars = " *"

            sig_style = "bold green" if sr.is_significant else "dim"
            sig_text = "YES" if sr.is_significant else "NO"

            table.add_row(
                sr.display_name,
                f"{sr.mean_score:.4f}",
                f"{sr.peak_score:.4f}",
                f"{sr.z_score:.2f}",
                f"{p_display:.4f}{stars}",
                f"[{sig_style}]{sig_text}[/{sig_style}]",
            )

        console.print(table)
    else:
        # No baselines — just show scores
        table = Table(title="Emotion Scores (no baseline comparison)", show_lines=True)
        table.add_column("Emotion", style="bold")
        table.add_column("Mean Score", justify="right")
        table.add_column("Peak", justify="right")
        table.add_column("Peak Time (s)", justify="right")
        table.add_column("Sustained (s)", justify="right")

        for es in report.emotion_scores:
            table.add_row(
                es.display_name,
                f"{es.mean_score:.4f}",
                f"{es.peak_score:.4f}",
                f"{es.peak_time_seconds:.0f}",
                f"{es.sustained_duration_seconds:.0f}",
            )

        console.print(table)
        console.print()
        console.print(
            "  [dim]No baselines available. Run "
            "'python -m scripts.build_baselines' to enable significance testing.[/dim]"
        )

    console.print()
