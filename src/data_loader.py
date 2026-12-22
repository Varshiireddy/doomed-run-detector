
import json
from pathlib import Path


def load_telemetry(file_path):
    """
    Load training telemetry from a JSONL file.

    Args:
        file_path: Path to the telemetry JSONL file.

    Returns:
        A list of dictionaries, where each dictionary
        represents one training run.
    """

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"Telemetry file not found: {file_path}"
        )

    records = []

    with file_path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON at line {line_number}"
                ) from error

            records.append(record)

    if not records:
        raise ValueError("No telemetry records found.")

    return records
