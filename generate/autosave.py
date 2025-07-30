import os
import json
import time
import threading
import glob
from rich.console import Console

console = Console()


class AutoSaveManager:
    """Manages auto-save functionality and backup cleanup."""

    def __init__(self, max_backups=5):
        self.evaluation_data = None
        self.output_file_path = None
        self.auto_save_timer = None
        self.auto_save_lock = threading.Lock()
        self.data_modification_lock = threading.Lock()
        self.max_backups = max_backups
        self.shutdown_requested = False

    def set_data(self, evaluation_data, output_file_path):
        """Set the data and file path for auto-saving."""
        self.evaluation_data = evaluation_data
        self.output_file_path = output_file_path

    def request_shutdown(self):
        """Request shutdown of auto-save."""
        self.shutdown_requested = True
        self.stop_auto_save_timer()

    def auto_save_data(self):
        """
        Automatically save evaluation data to file with thread safety.
        Implements rolling backup - keeps only the latest N backup files.
        """
        with self.auto_save_lock:
            if (
                self.evaluation_data
                and self.output_file_path
                and not self.shutdown_requested
            ):
                try:
                    # Create backup filename with timestamp
                    timestamp = time.strftime("%Y%m%d_%H%M%S")
                    backup_file = f"{self.output_file_path}.autosave_{timestamp}"

                    # Use data modification lock to ensure thread safety
                    with self.data_modification_lock:
                        # Save backup file
                        with open(backup_file, "w", encoding="utf-8") as f:
                            json.dump(
                                self.evaluation_data, f, ensure_ascii=False, indent=4
                            )

                        # Update the main file
                        with open(self.output_file_path, "w", encoding="utf-8") as f:
                            json.dump(
                                self.evaluation_data, f, ensure_ascii=False, indent=4
                            )

                    console.log(
                        f"[dim blue]Auto-saved progress to: {self.output_file_path} (backup: {backup_file})[/dim blue]"
                    )

                    # Clean up old backup files - keep only the latest N
                    self.cleanup_old_backups()

                except Exception as e:
                    console.log(f"[yellow]Auto-save failed: {str(e)}[/yellow]")

    def cleanup_old_backups(self):
        """
        Clean up old backup files, keeping only the latest ones.
        """
        try:
            # Find all auto-save backup files
            backup_pattern = f"{self.output_file_path}.autosave_*"
            backup_files = glob.glob(backup_pattern)

            if len(backup_files) <= self.max_backups:
                return  # No cleanup needed

            # Sort backup files by modification time (newest first)
            backup_files.sort(key=lambda f: os.path.getmtime(f), reverse=True)

            # Remove old backup files (keep only the latest max_backups)
            files_to_remove = backup_files[self.max_backups :]

            for old_file in files_to_remove:
                try:
                    os.remove(old_file)
                    console.log(
                        f"[dim yellow]Removed old backup: {os.path.basename(old_file)}[/dim yellow]"
                    )
                except Exception as e:
                    console.log(
                        f"[yellow]Failed to remove old backup {old_file}: {str(e)}[/yellow]"
                    )

        except Exception as e:
            console.log(f"[yellow]Failed to cleanup old backups: {str(e)}[/yellow]")

    def start_auto_save_timer(self, interval_seconds):
        """
        Start the auto-save timer.

        Args:
            interval_seconds: Interval in seconds between auto-saves
        """
        if interval_seconds and interval_seconds > 0:

            def auto_save_loop():
                if not self.shutdown_requested:
                    self.auto_save_data()
                    # Schedule next auto-save
                    self.auto_save_timer = threading.Timer(
                        interval_seconds, auto_save_loop
                    )
                    self.auto_save_timer.daemon = True
                    self.auto_save_timer.start()

            self.auto_save_timer = threading.Timer(interval_seconds, auto_save_loop)
            self.auto_save_timer.daemon = True
            self.auto_save_timer.start()
            console.print(
                f"[bold blue]Auto-save enabled: every {interval_seconds} seconds[/bold blue]"
            )

    def stop_auto_save_timer(self):
        """Stop the auto-save timer."""
        if self.auto_save_timer:
            self.auto_save_timer.cancel()
            self.auto_save_timer = None

    def save_current_progress(self):
        """Save current progress immediately (for shutdown handling)."""
        if self.evaluation_data and self.output_file_path:
            try:
                with self.auto_save_lock:
                    with open(self.output_file_path, "w", encoding="utf-8") as f:
                        json.dump(self.evaluation_data, f, ensure_ascii=False, indent=4)
                    console.print(
                        f"[bold green]Progress saved to: {self.output_file_path}[/bold green]"
                    )
                return True
            except Exception as e:
                console.print(f"[bold red]Failed to save progress: {str(e)}[/bold red]")
                return False
        return False

    def save_with_lock(self, output_file_path=None):
        """
        Save data with thread safety protection.

        Args:
            output_file_path: Optional path to save to, uses default if None
        """
        save_path = output_file_path or self.output_file_path
        if self.evaluation_data and save_path:
            try:
                with self.data_modification_lock:
                    with open(save_path, "w", encoding="utf-8") as f:
                        json.dump(self.evaluation_data, f, ensure_ascii=False, indent=4)
                return True
            except Exception as e:
                console.log(f"[yellow]Warning: Failed to save: {str(e)}[/yellow]")
                return False
        return False
