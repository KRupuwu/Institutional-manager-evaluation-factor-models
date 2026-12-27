"""Read the data source and label charts with it."""

import json

from config import PROC_DIR

SYNTHETIC_NOTICE = (
    "Synthetic validation data. These figures are not the performance of the named ETFs."
)


def load_metadata() -> dict:
    return json.loads((PROC_DIR / "metadata.json").read_text())


def notice(metadata: dict = None) -> str:
    metadata = metadata or load_metadata()
    if metadata["data_source"] == "synthetic":
        return SYNTHETIC_NOTICE
    return (
        "Sources: Yahoo Finance (adjusted close) and the Kenneth R. French Data Library. "
        f"{metadata['start_date'][:7]} to {metadata['end_date'][:7]}."
    )


def stamp(fig, metadata: dict = None) -> None:
    """Print the data source beneath a matplotlib figure."""
    metadata = metadata or load_metadata()
    color = "#b00020" if metadata["data_source"] == "synthetic" else "#555555"
    fig.text(0.5, -0.02, notice(metadata), ha="center", va="top", fontsize=11, color=color)
