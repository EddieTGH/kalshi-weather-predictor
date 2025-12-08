"""
Service for reading and tailing bot logs.
"""
import os
from typing import List, Optional
from datetime import datetime

from config import settings


class LogService:
    """Service for reading bot log files."""

    def __init__(self):
        """Initialize log service."""
        self.log_file = os.path.join(settings.BOT_LOGS_DIR, "bot.log")

    def get_latest_logs(self, lines: int = 100) -> List[str]:
        """
        Get the most recent log lines from bot.log.

        Args:
            lines: Number of lines to return (default 100)

        Returns:
            List of log lines (most recent last)
        """
        if not os.path.exists(self.log_file):
            return []

        try:
            with open(self.log_file, 'r') as f:
                # Read all lines
                all_lines = f.readlines()

                # Return last N lines
                return all_lines[-lines:] if len(all_lines) > lines else all_lines

        except Exception as e:
            print(f"Error reading log file: {e}")
            return []

    def search_logs(
        self,
        keyword: Optional[str] = None,
        lines: int = 100,
        date_filter: Optional[str] = None
    ) -> List[str]:
        """
        Search log file for specific keyword or date.

        Args:
            keyword: Keyword to search for (case-insensitive)
            lines: Maximum number of matching lines to return
            date_filter: Filter by date (YYYY-MM-DD format)

        Returns:
            List of matching log lines
        """
        if not os.path.exists(self.log_file):
            return []

        try:
            matching_lines = []

            with open(self.log_file, 'r') as f:
                for line in f:
                    # Apply filters
                    if keyword and keyword.lower() not in line.lower():
                        continue

                    if date_filter and date_filter not in line:
                        continue

                    matching_lines.append(line)

                    # Stop if we've reached the limit
                    if len(matching_lines) >= lines:
                        break

            return matching_lines

        except Exception as e:
            print(f"Error searching log file: {e}")
            return []

    def get_log_file_info(self) -> dict:
        """
        Get information about the log file.

        Returns:
            Dictionary with file info (size, last modified, etc.)
        """
        if not os.path.exists(self.log_file):
            return {
                "exists": False,
                "path": self.log_file
            }

        try:
            stat = os.stat(self.log_file)

            return {
                "exists": True,
                "path": self.log_file,
                "size_bytes": stat.st_size,
                "size_mb": round(stat.st_size / (1024 * 1024), 2),
                "last_modified": datetime.fromtimestamp(stat.st_mtime).isoformat(),
                "last_modified_timestamp": stat.st_mtime
            }

        except Exception as e:
            print(f"Error getting log file info: {e}")
            return {
                "exists": True,
                "path": self.log_file,
                "error": str(e)
            }


# Global log service instance
log_service = LogService()
