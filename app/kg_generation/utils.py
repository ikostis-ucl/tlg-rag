import re

IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def validate_sql_identifier(name: str, label: str) -> str:
    if not name:
        raise ValueError(f"{label} cannot be empty.")
    if not IDENTIFIER_RE.match(name):
        raise ValueError(
            f"Invalid {label} '{name}'. Use only letters, digits, and underscores, and do not start with a digit."
        )
    return name


def quote_cypher_string(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace("'", "\\'")
    return f"'{escaped}'"
