from rich.console import Console
from rich.progress import (
    Progress,
    TextColumn,
    BarColumn,
    TaskProgressColumn,
    TimeRemainingColumn,
    TimeElapsedColumn,
    SpinnerColumn,
)
from rich.panel import Panel
from rich.table import Table
from utils import get_model_color

console = Console()


def create_progress():
    """Create a progress tracker with standard columns."""
    return Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
    )


def create_summary_table(
    total_kaodian,
    model_tasks_count,
    vs_tasks_count,
    skipped_model_tasks=0,
    skipped_vs_tasks=0,
    resume_mode=False,
):
    """Create a summary table for the evaluation run."""
    summary_table = Table(title="Evaluation Summary")
    summary_table.add_column("Category", style="cyan")
    summary_table.add_column("Count", style="magenta")

    summary_table.add_row("Total Kaodian Items", str(total_kaodian))
    summary_table.add_row("Model Tasks", str(model_tasks_count))
    summary_table.add_row("VS Evaluation Tasks", str(vs_tasks_count))
    if resume_mode:
        summary_table.add_row("Skipped Model Tasks", str(skipped_model_tasks))
        summary_table.add_row("Skipped VS Tasks", str(skipped_vs_tasks))

    return summary_table


def show_title():
    """Display the application title."""
    title = """
    ╔═════════════════════════════════════════════════════════╗
    ║                                                         ║
    ║    Medical AI Evaluation Tool - Enhanced with Rich UI   ║
    ║                                                         ║
    ╚═════════════════════════════════════════════════════════╝
    """
    console.print(title, style="bold green")


def show_processing_info(
    json_file_path,
    models_to_run,
    run_vs_eval_tasks,
    vs_model,
    vs_concurrency,
    resume_mode,
):
    """Display processing information."""
    console.print(
        Panel(f"[bold]Processing file:[/bold] {json_file_path}", style="blue")
    )
    model_concurrency_str = ", ".join(
        [f"{model}(x{concurrency})" for model, concurrency in models_to_run.items()]
    )
    console.print(f"[bold]Models to run:[/bold] {model_concurrency_str}")

    if run_vs_eval_tasks:
        console.print(
            f"[bold]VS evaluations:[/bold] {run_vs_eval_tasks} using {vs_model} with concurrency {vs_concurrency}"
        )

    if resume_mode:
        console.print(
            "[bold yellow]Running in RESUME mode - skipping tasks that already have results[/bold yellow]"
        )


def show_model_task_info(model_tasks_grouped, models_to_run):
    """Display per-model task information."""
    total_concurrency = sum(models_to_run.values())
    console.print(
        Panel(
            "[bold]Executing model tasks with concurrency settings[/bold]",
            style="green",
        )
    )
    console.print(
        f"[bold]Total concurrency across all models: {total_concurrency}[/bold]"
    )

    # Show per-model task counts
    for model_name, tasks in model_tasks_grouped.items():
        console.print(
            f"[bold]{model_name}:[/bold] {len(tasks)} tasks with concurrency {models_to_run.get(model_name, 1)}"
        )


def log_worker_status(model_name, running_workers):
    """Log the worker status for a model."""
    if running_workers > 0:
        console.log(
            f"[bold green]{model_name}: {running_workers} workers started immediately[/bold green]"
        )
    else:
        console.log(f"[yellow]{model_name}: No tasks to process[/yellow]")


class ProgressManager:
    """Manages progress tracking for model and VS evaluation tasks."""

    def __init__(self):
        self.model_progress_tasks = {}
        self.active_tasks = {}
        self.active_workers = {}

    def setup_model_progress_tasks(self, progress, model_tasks_grouped):
        """Set up progress tasks for each model."""
        for model_name, tasks in model_tasks_grouped.items():
            task_id = progress.add_task(
                description=f"[cyan]{model_name} progress (0/{len(tasks)})",
                total=len(tasks),
            )
            self.model_progress_tasks[model_name] = {
                "task_id": task_id,
                "completed": 0,
                "total": len(tasks),
            }

    def setup_worker_tasks(self, progress, models_to_run):
        """Set up worker tasks for each model."""
        worker_id_counter = 0
        for model_name, concurrency in models_to_run.items():
            for i in range(concurrency):
                task_id = progress.add_task(
                    description=f"[green]{model_name} Worker {i + 1}/{concurrency}",
                    total=1,
                    visible=False,
                )
                self.active_tasks[worker_id_counter] = {
                    "task_id": task_id,
                    "worker_id": worker_id_counter,
                    "model_name": model_name,
                    "model_worker_id": i + 1,
                    "running": False,
                }
                worker_id_counter += 1

    def setup_vs_workers(self, progress, vs_concurrency):
        """Set up worker tasks for VS evaluations."""
        for i in range(vs_concurrency):
            task_id = progress.add_task(
                description=f"[magenta]VS Worker {i + 1}/{vs_concurrency}",
                total=1,
                visible=False,
            )
            self.active_workers[i] = {
                "task_id": task_id,
                "worker_id": i + 1,
                "running": False,
            }

    def update_model_progress(self, progress, model_name):
        """Update progress for a specific model."""
        if model_name in self.model_progress_tasks:
            model_progress = self.model_progress_tasks[model_name]
            model_progress["completed"] += 1
            progress.update(
                model_progress["task_id"],
                completed=model_progress["completed"],
                description=f"[{get_model_color(model_name)}]{model_name} progress ({model_progress['completed']}/{model_progress['total']})",
            )
