"""
Frontend data logger for weather trading bot.

Logs structured data to JSON/JSONL files for easy consumption by frontend.
All files written to frontend_data/ directory.
"""
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Any
from datetime import datetime


class FrontendLogger:
    """
    Logs bot data in structured format for frontend consumption.

    Files created:
    - predictions.jsonl: Ensemble predictions (append-only)
    - observations.jsonl: NWS 5-minute observations (append-only)
    - signals.jsonl: Trade signals/decisions (append-only)
    - active_positions.json: Current positions (overwritten)
    - position_history.jsonl: Completed positions (append-only)
    - config.json: Bot configuration (overwritten)
    - pnl.json: Current P&L summary (overwritten)
    """

    def __init__(self, data_dir: str = "frontend_data"):
        """
        Initialize frontend logger.

        Args:
            data_dir: Directory to write log files (relative to bot root)
        """
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)

        # File paths
        self.predictions_file = self.data_dir / "predictions.jsonl"
        self.observations_file = self.data_dir / "observations.jsonl"
        self.signals_file = self.data_dir / "signals.jsonl"
        self.active_positions_file = self.data_dir / "active_positions.json"
        self.position_history_file = self.data_dir / "position_history.jsonl"
        self.config_file = self.data_dir / "config.json"
        self.pnl_file = self.data_dir / "pnl.json"

    def log_prediction(
        self,
        target_date: str,
        mu: float,
        sigma: float,
        models: Optional[Dict[str, float]] = None
    ):
        """
        Log ensemble prediction.

        Args:
            target_date: Date being predicted (YYYY-MM-DD)
            mu: Ensemble mean temperature (°F)
            sigma: Ensemble standard deviation (°F)
            models: Individual model predictions (optional)
        """
        data = {
            "timestamp": time.time(),
            "iso_time": datetime.now().isoformat(),
            "target_date": target_date,
            "mu": round(mu, 2),
            "sigma": round(sigma, 2),
            "models": models or {}
        }
        self._append_jsonl(self.predictions_file, data)

    def log_observation(self, temperature_f: float, station: str = "KDEN"):
        """
        Log NWS observation.

        Args:
            temperature_f: Current temperature (°F)
            station: NWS station ID
        """
        data = {
            "timestamp": time.time(),
            "iso_time": datetime.now().isoformat(),
            "temperature_f": round(temperature_f, 1),
            "station": station
        }
        self._append_jsonl(self.observations_file, data)

    def log_signal(
        self,
        ticker: str,
        side: str,
        threshold: float,
        model_prob: float,
        market_prob: float,
        edge: float,
        kelly_fraction: float,
        bet_size_cents: int,
        count: int,
        decision: str
    ):
        """
        Log trade signal/decision.

        Args:
            ticker: Market ticker
            side: "yes" or "no"
            threshold: Temperature threshold (°F)
            model_prob: Model probability (0-1)
            market_prob: Market implied probability (0-1)
            edge: Edge (model_prob - market_prob)
            kelly_fraction: Kelly criterion fraction
            bet_size_cents: Bet size in cents
            count: Number of contracts
            decision: "BUY", "SKIP", "NO_EDGE", etc.
        """
        data = {
            "timestamp": time.time(),
            "iso_time": datetime.now().isoformat(),
            "ticker": ticker,
            "side": side,
            "threshold": threshold,
            "model_prob": round(model_prob, 4),
            "market_prob": round(market_prob, 4),
            "edge": round(edge, 4),
            "kelly_fraction": round(kelly_fraction, 4),
            "bet_size_cents": bet_size_cents,
            "count": count,
            "decision": decision
        }
        self._append_jsonl(self.signals_file, data)

    def update_active_positions(self, positions: List[Dict[str, Any]]):
        """
        Update active positions (overwrites file).

        Args:
            positions: List of position dicts with keys:
                - ticker, side, threshold, entry_price, entry_time,
                  count, current_price, unrealized_pnl_cents
        """
        data = {
            "timestamp": time.time(),
            "iso_time": datetime.now().isoformat(),
            "positions": positions
        }
        self._write_json(self.active_positions_file, data)

    def log_position_closed(
        self,
        ticker: str,
        side: str,
        threshold: float,
        entry_price: int,
        exit_price: int,
        count: int,
        entry_time: float,
        exit_time: float,
        realized_pnl_cents: int,
        exit_reason: str
    ):
        """
        Log completed position.

        Args:
            ticker: Market ticker
            side: "yes" or "no"
            threshold: Temperature threshold (°F)
            entry_price: Entry price (cents)
            exit_price: Exit price (cents)
            count: Number of contracts
            entry_time: Entry timestamp
            exit_time: Exit timestamp
            realized_pnl_cents: Realized P&L in cents
            exit_reason: "THRESHOLD_CROSSED", "MANUAL", "EXPIRED", etc.
        """
        data = {
            "timestamp": exit_time,
            "iso_time": datetime.fromtimestamp(exit_time).isoformat(),
            "ticker": ticker,
            "side": side,
            "threshold": threshold,
            "entry_price": entry_price,
            "exit_price": exit_price,
            "count": count,
            "entry_time": entry_time,
            "exit_time": exit_time,
            "hold_duration_seconds": exit_time - entry_time,
            "realized_pnl_cents": realized_pnl_cents,
            "exit_reason": exit_reason
        }
        self._append_jsonl(self.position_history_file, data)

    def update_config(self, config: Dict[str, Any]):
        """
        Update bot configuration (overwrites file).

        Args:
            config: Configuration dict with keys:
                - max_exposure_cents, prediction_interval_hours,
                  nws_poll_interval_seconds, min_edge, kelly_fraction, etc.
        """
        data = {
            "timestamp": time.time(),
            "iso_time": datetime.now().isoformat(),
            "config": config
        }
        self._write_json(self.config_file, data)

    def update_pnl(
        self,
        total_realized_pnl_cents: int,
        total_unrealized_pnl_cents: int,
        total_trades: int,
        winning_trades: int,
        losing_trades: int
    ):
        """
        Update P&L summary (overwrites file).

        Args:
            total_realized_pnl_cents: Total realized P&L (cents)
            total_unrealized_pnl_cents: Total unrealized P&L (cents)
            total_trades: Total completed trades
            winning_trades: Number of winning trades
            losing_trades: Number of losing trades
        """
        win_rate = winning_trades / total_trades if total_trades > 0 else 0

        data = {
            "timestamp": time.time(),
            "iso_time": datetime.now().isoformat(),
            "total_realized_pnl_cents": total_realized_pnl_cents,
            "total_unrealized_pnl_cents": total_unrealized_pnl_cents,
            "total_pnl_cents": total_realized_pnl_cents + total_unrealized_pnl_cents,
            "total_trades": total_trades,
            "winning_trades": winning_trades,
            "losing_trades": losing_trades,
            "win_rate": round(win_rate, 3)
        }
        self._write_json(self.pnl_file, data)

    def _append_jsonl(self, filepath: Path, data: dict):
        """Append JSON line to file."""
        with open(filepath, 'a') as f:
            f.write(json.dumps(data) + '\n')

    def _write_json(self, filepath: Path, data: dict):
        """Write JSON to file (overwrite)."""
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
