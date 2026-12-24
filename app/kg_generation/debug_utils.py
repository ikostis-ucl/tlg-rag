from __future__ import annotations

from tqdm.auto import tqdm


def debug_write(enabled: bool, message: str) -> None:
    """Print debug messages without breaking tqdm rendering."""
    if not enabled:
        return
    tqdm.write(f"[KG-DEBUG] {message}")


def _full_text(value: object) -> str:
    return str(value).strip()


def format_node_debug(label: str, properties: dict[str, object]) -> str:
    """Return text-only node info for debug output."""
    if label == "EVENT":
        text = _full_text(properties.get("text", ""))
        return f"EVENT[text={text or '<empty>'}]"
    if label == "ACTOR":
        text = _full_text(properties.get("name", ""))
        return f"ACTOR[text={text or '<empty>'}]"
    if label == "DETAIL":
        text = _full_text(properties.get("value", ""))
        return f"DETAIL[text={text or '<empty>'}]"
    if label == "TIMEPOINT":
        text = _full_text(properties.get("iso_datetime", ""))
        return f"TIMEPOINT[text={text or '<empty>'}]"
    return f"{label}[text=<empty>]"


def format_event_context_debug(text: str, timepoint_iso: str | None) -> str:
    """Return text-only EVENT context info for event-linking debug output."""
    tp = (timepoint_iso or "<none>").strip() or "<none>"
    return f"EVENT[text={_full_text(text) or '<empty>'}; timepoint={tp}]"
