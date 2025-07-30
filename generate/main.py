#!/usr/bin/env python3
import argparse
import os
import shutil
import signal
import sys
from rich.console import Console
from rich.panel import Panel

from config import DEFAULT_MODELS, DEFAULT_VS
from utils import parse_time_interval, parse_models_with_concurrency
from evaluator import MedicalAIEvaluator
from progress import show_title

console = Console()

# Global evaluator instance for signal handling
evaluator_instance = None


def signal_handler(signum, frame):
    """Handle Ctrl+C gracefully by saving current progress"""
    global evaluator_instance
    console.print(
        "\n[bold yellow]Interrupt signal received. Saving current progress...[/bold yellow]"
    )

    if evaluator_instance:
        evaluator_instance.request_shutdown()
        if evaluator_instance.autosave_manager.save_current_progress():
            console.print("[bold green]Progress saved successfully[/bold green]")

    console.print(
        "[yellow]You can resume this run later using the --resume flag[/yellow]"
    )
    sys.exit(0)


def parse_vs_pairs(vs_pairs_args, vs_mode="pairwise"):
    """Parse VS pairs from command line arguments."""
    vs_tasks = []
    if vs_pairs_args:
        if vs_mode == "grouped":
            # Group all models together for multi-model evaluation
            all_models = set(["MG"])  # Always include MG as reference
            for pair_str in vs_pairs_args:
                parts = pair_str.split(":")
                if len(parts) != 2:
                    console.print(
                        f"Warning: Invalid VS pair format '{pair_str}'. Expected 'model1:model2'."
                    )
                    continue
                all_models.add(parts[0])
                all_models.add(parts[1])

            # Create a single grouped task
            if len(all_models) > 1:
                vs_tasks.append(("grouped", sorted(list(all_models))))
                console.print(
                    f"[cyan]Grouped VS mode: evaluating {sorted(list(all_models))} together[/cyan]"
                )
        else:
            # Traditional pairwise mode
            for pair_str in vs_pairs_args:
                parts = pair_str.split(":")
                if len(parts) != 2:
                    console.print(
                        f"Warning: Invalid VS pair format '{pair_str}'. Expected 'model1:model2'."
                    )
                    continue
                # Always put "MG" as the first model in each pair
                if parts[0] != "MG":
                    console.print(
                        f"Warning: First model in VS pair must be 'MG'. Reordering '{pair_str}' to 'MG:{parts[1]}'."
                    )
                    vs_tasks.append(("MG", parts[1]))
                else:
                    vs_tasks.append((parts[0], parts[1]))
    else:
        # Default VS tasks
        vs_tasks = DEFAULT_VS
    return vs_tasks


def setup_output_file(json_file_path, output_file_arg, resume_mode, backup_suffix):
    """Set up output file and create backup if needed."""
    output_file_path = output_file_arg

    # If no output file specified, use the input file and create a backup
    if not output_file_path:
        output_file_path = json_file_path
        if not resume_mode:
            base, ext = os.path.splitext(json_file_path)
            backup_file_path = f"{base}{backup_suffix}{ext}"

            # Create backup of original file
            try:
                shutil.copy2(json_file_path, backup_file_path)
                console.print(f"Created backup of original file at: {backup_file_path}")
            except Exception as e:
                console.print(f"Error creating backup file: {str(e)}")
                sys.exit(1)
        else:
            console.print("[yellow]Resume mode: skipping backup creation[/yellow]")

    return output_file_path


def main():
    global evaluator_instance

    parser = argparse.ArgumentParser(
        description="Run LLM evaluations on test cases from a JSON file."
    )
    parser.add_argument(
        "--json_file",
        type=str,
        required=True,
        help="Path to the input JSON file containing test cases.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=DEFAULT_MODELS,
        help=f"Space-separated list of model names to run with optional concurrency (e.g., 'MG 2 deepseek-r1 3'). Defaults to: {', '.join(DEFAULT_MODELS)}",
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default=None,
        help="Path to save the updated JSON file. Defaults to input file with original backed up.",
    )
    parser.add_argument(
        "--run_vs",
        action="store_true",
        default=False,
        help="Run VS evaluations comparing model outputs.",
    )
    parser.add_argument(
        "--vs_pairs",
        nargs="+",
        default=None,
        help="Space-separated list of model pairs to compare in format 'model1:model2'. "
        "Default is 'MG:deepseek-r1'.",
    )
    parser.add_argument(
        "--vs_mode",
        type=str,
        choices=["pairwise", "grouped"],
        default="pairwise",
        help="VS evaluation mode: 'pairwise' for traditional 1v1 comparisons, "
        "'grouped' for multi-model evaluation. Defaults to 'pairwise'.",
    )
    parser.add_argument(
        "--vs_model",
        type=str,
        default="deepseek-r1",
        help="The model to use for VS evaluation. Defaults to 'deepseek-r1'.",
    )
    parser.add_argument(
        "--vs_concurrency",
        type=int,
        default=1,
        help="Number of concurrent VS evaluations to run. Defaults to 1.",
    )
    parser.add_argument(
        "--backup_suffix",
        type=str,
        default="_origin",
        help="Suffix to add to the backup file. Defaults to '_origin'.",
    )
    parser.add_argument(
        "--live_status",
        action="store_true",
        default=False,
        help="Show live task status in a scrollable display. Defaults to False.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        default=False,
        help="Resume mode: skip tasks that already have results. Defaults to False.",
    )
    parser.add_argument(
        "--save_interval",
        type=str,
        default=None,
        help="Auto-save interval (e.g., '30s', '5min', '1h'). Defaults to None (disabled).",
    )
    parser.add_argument(
        "--max_backups",
        type=int,
        default=5,
        help="Maximum number of auto-save backup files to keep. Defaults to 5.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        default=False,
        help="Enable verbose output. Defaults to False.",
    )
    parser.add_argument(
        "--no_population",
        action="store_true",
        default=False,
        help="Exclude the '人群' field when generating test case JSON. Defaults to False.",
    )
    parser.add_argument(
        "--eval_shuffle",
        action="store_true",
        default=False,
        help="Shuffle the order of kaodian items and test cases for randomized evaluation. Defaults to False.",
    )

    args = parser.parse_args()

    # Configure rich console settings
    console.record = args.live_status
    if args.live_status:
        console.print(
            Panel(
                "[bold yellow]Running in live status mode - task updates will be displayed in real-time[/bold yellow]"
            )
        )

    # Parse models with concurrency
    models_concurrency = parse_models_with_concurrency(args.models)

    # Parse auto-save interval
    auto_save_interval_seconds = None
    if args.save_interval:
        try:
            auto_save_interval_seconds = parse_time_interval(args.save_interval)
            console.print(
                f"[bold blue]Auto-save configured: every {args.save_interval} ({auto_save_interval_seconds} seconds)[/bold blue]"
            )
        except ValueError as e:
            console.print(f"[bold red]Error parsing save interval:[/bold red] {str(e)}")
            sys.exit(1)

    # Set up output file
    output_file_path = setup_output_file(
        args.json_file, args.output_file, args.resume, args.backup_suffix
    )

    # Parse VS pairs if provided
    vs_tasks = None
    if args.run_vs:
        vs_tasks = parse_vs_pairs(args.vs_pairs, args.vs_mode)
        console.print(f"VS evaluation tasks ({args.vs_mode} mode): {vs_tasks}")

    # Show title and register signal handler
    show_title()
    signal.signal(signal.SIGINT, signal_handler)

    # Create evaluator instance and process
    try:
        evaluator_instance = MedicalAIEvaluator()
        evaluator_instance.process_evaluation_file(
            args.json_file,
            models_concurrency,
            output_file_path,
            vs_tasks,
            args.vs_model,
            args.vs_concurrency,
            args.resume,
            auto_save_interval_seconds,
            args.max_backups,
            args.verbose,
            args.no_population,
            args.eval_shuffle,
        )
    except Exception as e:
        console.print(f"[bold red]Unhandled error: {str(e)}[/bold red]")
        import traceback

        console.print(traceback.format_exc(), style="red")


if __name__ == "__main__":
    main()

# Example usage:
# python main.py --json_file ./all_sample.json --models MG 2 deepseek-r1 3 --run_vs --vs_pairs MG:deepseek-r1 --vs_concurrency 2
# python main.py --json_file ./all_sample.json --models MG 2 --save_interval 30s --resume
# python main.py --json_file ./all_sample.json --models MG 1 deepseek-r1 1 --save_interval 5min --run_vs
# python main.py --json_file ./all_sample.json --models MG 1 --save_interval 1min --max_backups 3 --resume
# python main.py --json_file ./all_sample.json --models claude 2 o3 2 --run_vs
# python main.py --json_file ./all_sample.json --models MG 1 deepseek-r1 1 --run_vs --no_population  # Exclude '人群' field
# python main.py --json_file ./all_sample.json --models MG 2 --no_population --save_interval 30s  # Use without population field
