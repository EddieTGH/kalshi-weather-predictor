"""
Service for reading JSONL files with caching based on file modification time.
"""
import json
import os
from typing import List, Optional, Dict, Any
from datetime import datetime

from config import settings
from utils.cache import cache
from models import Prediction, Signal, Observation


class FileService:
    """Service for reading bot data files."""

    def __init__(self):
        """Initialize file service."""
        self.predictions_file = os.path.join(settings.FRONTEND_DATA_DIR, "predictions.jsonl")
        self.signals_file = os.path.join(settings.FRONTEND_DATA_DIR, "signals.jsonl")
        self.observations_file = os.path.join(settings.FRONTEND_DATA_DIR, "observations.jsonl")
        self.active_positions_file = os.path.join(settings.FRONTEND_DATA_DIR, "active_positions.json")

    def _get_file_mtime(self, filepath: str) -> float:
        """Get file modification time."""
        try:
            return os.path.getmtime(filepath)
        except OSError:
            return 0.0

    def _read_jsonl(self, filepath: str) -> List[Dict[str, Any]]:
        """Read JSONL file and return list of records."""
        if not os.path.exists(filepath):
            return []

        records = []
        with open(filepath, 'r') as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError as e:
                        print(f"Warning: Skipping invalid JSON line in {filepath}: {e}")
                        continue

        return records

    def _read_json(self, filepath: str) -> Optional[Dict[str, Any]]:
        """Read JSON file and return parsed content."""
        if not os.path.exists(filepath):
            return None

        try:
            with open(filepath, 'r') as f:
                return json.load(f)
        except json.JSONDecodeError as e:
            print(f"Warning: Invalid JSON in {filepath}: {e}")
            return None

    def _get_cached_or_read_jsonl(
        self,
        filepath: str,
        cache_key: str
    ) -> List[Dict[str, Any]]:
        """
        Get JSONL data from cache or read from file if cache is stale.

        Args:
            filepath: Path to JSONL file
            cache_key: Cache key for storing data

        Returns:
            List of records from JSONL file
        """
        # Check if file exists
        if not os.path.exists(filepath):
            return []

        # Get current file mtime
        current_mtime = self._get_file_mtime(filepath)

        # Try to get from cache
        cache_key_mtime = f"{cache_key}_mtime"
        cached_mtime = cache.get(cache_key_mtime)
        cached_data = cache.get(cache_key)

        # If cache is valid (same mtime), return cached data
        if cached_mtime is not None and cached_mtime == current_mtime and cached_data is not None:
            return cached_data

        # Cache is stale or doesn't exist, read from file
        data = self._read_jsonl(filepath)

        # Store in cache (no TTL, only invalidate on file change)
        cache.set(cache_key, data, ttl=86400)  # 24 hours TTL as fallback
        cache.set(cache_key_mtime, current_mtime, ttl=86400)

        return data

    def get_predictions(self, limit: Optional[int] = None) -> List[Prediction]:
        """
        Get all predictions from predictions.jsonl.

        Args:
            limit: Maximum number of predictions to return (most recent first)

        Returns:
            List of Prediction objects
        """
        data = self._get_cached_or_read_jsonl(
            self.predictions_file,
            "predictions_data"
        )

        # Convert to Prediction models
        predictions = [Prediction(**record) for record in data]

        # Sort by timestamp descending (most recent first)
        predictions.sort(key=lambda x: x.timestamp, reverse=True)

        if limit:
            predictions = predictions[:limit]

        return predictions

    def get_latest_prediction(self) -> Optional[Prediction]:
        """Get the most recent prediction."""
        predictions = self.get_predictions(limit=1)
        return predictions[0] if predictions else None

    def get_signals(
        self,
        target_date: Optional[str] = None,
        limit: Optional[int] = None
    ) -> List[Signal]:
        """
        Get trading signals from signals.jsonl.

        Args:
            target_date: Filter by target date (YYYY-MM-DD)
            limit: Maximum number of signals to return (most recent first)

        Returns:
            List of Signal objects
        """
        data = self._get_cached_or_read_jsonl(
            self.signals_file,
            "signals_data"
        )

        # Convert to Signal models
        signals = [Signal(**record) for record in data]

        # Filter by target_date if provided
        if target_date:
            # Get the latest prediction to match signals with its target_date
            latest_pred = self.get_latest_prediction()
            if latest_pred and latest_pred.target_date == target_date:
                # Filter signals around the prediction time
                pred_time = latest_pred.timestamp
                signals = [s for s in signals if abs(s.timestamp - pred_time) < 300]  # Within 5 min

        # Sort by timestamp descending
        signals.sort(key=lambda x: x.timestamp, reverse=True)

        if limit:
            signals = signals[:limit]

        return signals

    def get_latest_signals(self) -> List[Signal]:
        """Get the most recent set of trading signals (from latest prediction run)."""
        latest_pred = self.get_latest_prediction()
        if not latest_pred:
            return []

        return self.get_signals(target_date=latest_pred.target_date)

    def get_observations(
        self,
        limit: Optional[int] = None,
        date: Optional[str] = None
    ) -> List[Observation]:
        """
        Get weather observations from observations.jsonl.

        Args:
            limit: Maximum number of observations to return (most recent first)
            date: Filter by date (YYYY-MM-DD)

        Returns:
            List of Observation objects
        """
        data = self._get_cached_or_read_jsonl(
            self.observations_file,
            "observations_data"
        )

        # Convert to Observation models
        observations = [Observation(**record) for record in data]

        # Filter by date if provided
        if date:
            observations = [
                obs for obs in observations
                if obs.iso_time.startswith(date)
            ]

        # Sort by timestamp descending
        observations.sort(key=lambda x: x.timestamp, reverse=True)

        if limit:
            observations = observations[:limit]

        return observations

    def get_latest_observation(self) -> Optional[Observation]:
        """Get the most recent weather observation from file."""
        observations = self.get_observations(limit=1)
        return observations[0] if observations else None


# Global file service instance
file_service = FileService()
