"""Local case guidance for the diagnostic workflow."""
import json
from pathlib import Path


def guidance(engine_model: str, anomaly_type: str | None) -> dict | None:
    """Read a fresh card for this diagnosis, or defer to the manual search."""
    path = Path(__file__).resolve().parent / "007_хакатон_ИИ" / "case_guidance.json"
    try:
        cards = json.loads(path.read_text(encoding="utf-8"))["cards"]
        card = cards[engine_model][anomaly_type]
        if isinstance(card, dict) and {"text", "sources", "operations", "spare_parts", "urgency"} <= card.keys():
            return card
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None
