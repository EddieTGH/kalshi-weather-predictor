import json
import time
from typing import Any, Dict
from pathlib import Path

class StateLogger:
    def __init__(self, filepath: str = "data/trade_history.jsonl"):
        self.filepath = Path(filepath)
        self.filepath.touch(exist_ok=True)

    def log(self, event_type: str, data: Dict[str, Any]):
        event = {
            "ts": int(time.time() * 1000),
            "type": event_type,
            **data
        }
        with open(self.filepath, 'a') as f:
            f.write(json.dumps(event) + '\n')

    def read_all(self):
        if not self.filepath.exists():
            return []
        with open(self.filepath, 'r') as f:
            return [json.loads(line.strip()) for line in f if line.strip()]
