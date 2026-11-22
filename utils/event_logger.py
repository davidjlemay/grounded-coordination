"""JSONL grounding event log. One line per (scenario, turn)."""
import json
from pathlib import Path
from typing import Any, Dict, List, Optional


class EventLogger:
    def __init__(self, path: str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = open(self.path, "a", buffering=1)

    def log(
        self,
        scenario_id: str,
        turn_idx: int,
        event_type: str,
        speaker: str,
        gt_A_knows: bool,
        gt_B_knows: bool,
        llm_A_predicts_B_knows: Optional[str] = None,
        llm_B_predicts_A_knows: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        record = dict(
            scenario_id=scenario_id,
            turn_idx=turn_idx,
            event_type=event_type,
            speaker=speaker,
            gt_A_knows=gt_A_knows,
            gt_B_knows=gt_B_knows,
            llm_A_predicts_B_knows=llm_A_predicts_B_knows,
            llm_B_predicts_A_knows=llm_B_predicts_A_knows,
            **kwargs,
        )
        self._f.write(json.dumps(record) + "\n")

    def close(self) -> None:
        self._f.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def load_events(path: str) -> List[Dict]:
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records
