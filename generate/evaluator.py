import json
import random
import concurrent.futures
from rich.console import Console
from rich.panel import Panel

from config import M2K
from autosave import AutoSaveManager
from tasks import TaskProcessor
from progress import (
    create_progress,
    create_summary_table,
    show_processing_info,
    show_model_task_info,
    log_worker_status,
    ProgressManager,
)
from utils import get_model_color

console = Console()


class MedicalAIEvaluator:
    """Main evaluator class for processing medical AI evaluations."""

    def __init__(self):
        self.autosave_manager = AutoSaveManager()
        self.task_processor = None  # Will be initialized with no_population parameter
        self.shutdown_requested = False

    def request_shutdown(self):
        """Request shutdown of the evaluator."""
        self.shutdown_requested = True
        self.autosave_manager.request_shutdown()

    def load_evaluation_data(self, json_file_path):
        """Load evaluation data from JSON file."""
        try:
            with open(json_file_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except FileNotFoundError:
            console.print(
                f"[bold red]Error:[/bold red] Input JSON file not found at {json_file_path}"
            )
            return None
        except json.JSONDecodeError:
            console.print(
                f"[bold red]Error:[/bold red] Could not decode JSON from {json_file_path}. Please ensure it's valid JSON."
            )
            return None

    def collect_tasks(
        self,
        evaluation_data,
        models_to_run,
        run_vs_eval_tasks,
        resume_mode,
        verbose=False,
    ):
        """Collect all model and VS tasks that need to be executed."""
        model_tasks = []
        vs_tasks = []
        skipped_model_tasks = 0
        skipped_vs_tasks = 0

        total_kaodian = len(evaluation_data)
        total_cases = sum(
            len(item["设计的考题内容"].get("最具代表性的测试case", []))
            for item in evaluation_data
            if isinstance(item.get("设计的考题内容"), dict)
        )

        # Use scanning progress
        with create_progress() as progress:
            kaodian_task = progress.add_task(
                description="[green]Scanning kaodian items...", total=total_kaodian
            )
            case_task = progress.add_task(
                description="[cyan]Scanning all cases...",
                total=total_cases,
                visible=total_cases > 0,
            )

            current_case = 0
            resume_log_limit = 20
            resume_skipped_model_count = 0
            resume_skipped_vs_count = 0

            for i, kaodian_item in enumerate(evaluation_data):
                if self.shutdown_requested:
                    console.print(
                        "[yellow]Shutdown requested, stopping scanning[/yellow]"
                    )
                    break

                kaodian_id = kaodian_item.get("考点", {}).get(
                    "编号", f"Unknown ID {i + 1}"
                )
                progress.update(
                    kaodian_task,
                    advance=1,
                    description=f"[green]Scanning 考点 {i + 1}/{total_kaodian}: {kaodian_id}",
                )

                if not isinstance(
                    kaodian_item.get("设计的考题内容"), dict
                ) or not isinstance(
                    kaodian_item["设计的考题内容"].get("最具代表性的测试case"), list
                ):
                    console.log(
                        f"  Skipping 考点 {kaodian_id} due to missing or malformed test cases.",
                        style="yellow",
                    )
                    continue

                test_cases = kaodian_item["设计的考题内容"]["最具代表性的测试case"]

                for j, test_case in enumerate(test_cases):
                    current_case += 1
                    case_id = f"{j + 1}/{len(test_cases)}"

                    progress.update(
                        case_task,
                        advance=1,
                        description=f"[cyan]Scanning case {current_case}/{total_cases} (考点 {kaodian_id}, {case_id})",
                    )

                    input_prompt = test_case.get("输入 case") or test_case.get(
                        "输入case"
                    )
                    if not input_prompt:
                        console.log(
                            "    Skipping case due to missing input prompt.",
                            style="yellow",
                        )
                        continue

                    # Collect model tasks
                    for model_name in models_to_run:
                        json_field = M2K.get(model_name, model_name)

                        # For MG model, check both mg_res and mg_sessionid
                        has_result = json_field in test_case and test_case[json_field]
                        if model_name == "MG":
                            has_result = (
                                has_result
                                and "mg_sessionid" in test_case
                                and test_case["mg_sessionid"]
                            )

                        if not has_result:
                            # Pass kaodian_info and case_info for sessionid generation
                            kaodian_info = kaodian_item.get("考点", {})
                            case_info = test_case
                            model_tasks.append(
                                (
                                    test_case,
                                    input_prompt,
                                    model_name,
                                    kaodian_info,
                                    case_info,
                                    None,
                                    None,
                                )
                            )
                        elif resume_mode:
                            skipped_model_tasks += 1
                            resume_skipped_model_count += 1
                            if resume_skipped_model_count <= resume_log_limit:
                                console.log(
                                    f"    Skipping existing result for model '{model_name}' in 考点 {kaodian_id}, Case {case_id}",
                                    style="dim",
                                )
                            elif resume_skipped_model_count == resume_log_limit + 1:
                                console.log(
                                    "    [dim](Further skipped model task logs suppressed for performance)[/dim]"
                                )

                    # Collect VS tasks
                    if run_vs_eval_tasks:
                        for vs_pair in run_vs_eval_tasks:
                            # Generate appropriate field name based on VS mode
                            if vs_pair[0] == "grouped":
                                # For grouped evaluation, create a field name that includes all models
                                model_names = "_".join(vs_pair[1])
                                vs_field = f"grouped_{model_names}_eval"
                                display_name = (
                                    f"grouped evaluation: {', '.join(vs_pair[1])}"
                                )

                                # Check if grouped result exists AND all pairwise results exist
                                needs_processing = True
                                if vs_field in test_case and test_case[vs_field]:
                                    # Check if all expected pairwise results exist
                                    all_pairwise_exist = True
                                    for other_model in vs_pair[1]:
                                        if other_model.upper() != "MG":
                                            pairwise_field = f"MG_vs_{other_model}_eval"
                                            if (
                                                pairwise_field not in test_case
                                                or not test_case[pairwise_field]
                                            ):
                                                all_pairwise_exist = False
                                                break

                                    if all_pairwise_exist:
                                        needs_processing = False
                                        if resume_mode:
                                            skipped_vs_tasks += 1
                                            resume_skipped_vs_count += 1
                                            if (
                                                resume_skipped_vs_count
                                                <= resume_log_limit
                                            ):
                                                console.log(
                                                    f"    Skipping existing VS evaluation for {display_name} in 考点 {kaodian_id}, Case {case_id}",
                                                    style="dim",
                                                )
                                            elif (
                                                resume_skipped_vs_count
                                                == resume_log_limit + 1
                                            ):
                                                console.log(
                                                    "    [dim](Further skipped VS task logs suppressed for performance)[/dim]"
                                                )
                                    else:
                                        # Grouped result exists but pairwise extraction incomplete
                                        if resume_mode:
                                            console.log(
                                                f"    Re-processing grouped evaluation for {display_name} in 考点 {kaodian_id}, Case {case_id} (pairwise extraction needed)",
                                                style="yellow",
                                            )

                                if needs_processing:
                                    vs_tasks.append(
                                        (
                                            kaodian_item,
                                            test_case,
                                            vs_pair,
                                            None,
                                            kaodian_id,
                                            case_id,
                                            None,
                                            None,
                                        )
                                    )
                            else:
                                # Traditional pairwise field name
                                vs_field = f"{vs_pair[0]}_vs_{vs_pair[1]}_eval"
                                display_name = f"{vs_pair[0]} vs {vs_pair[1]}"

                                if vs_field not in test_case or not test_case[vs_field]:
                                    vs_tasks.append(
                                        (
                                            kaodian_item,
                                            test_case,
                                            vs_pair,
                                            None,
                                            kaodian_id,
                                            case_id,
                                            None,
                                            None,
                                        )
                                    )
                                elif resume_mode:
                                    skipped_vs_tasks += 1
                                    resume_skipped_vs_count += 1
                                    if resume_skipped_vs_count <= resume_log_limit:
                                        console.log(
                                            f"    Skipping existing VS evaluation for {display_name} in 考点 {kaodian_id}, Case {case_id}",
                                            style="dim",
                                        )
                                    elif (
                                        resume_skipped_vs_count == resume_log_limit + 1
                                    ):
                                        console.log(
                                            "    [dim](Further skipped VS task logs suppressed for performance)[/dim]"
                                        )

        return (
            model_tasks,
            vs_tasks,
            skipped_model_tasks,
            skipped_vs_tasks,
            total_kaodian,
        )

    def execute_model_tasks(
        self, model_tasks, models_to_run, evaluation_data, output_file_path
    ):
        """Execute model tasks with concurrent processing."""
        if not model_tasks:
            return

        # Group tasks by model
        model_tasks_grouped = {}
        for task in model_tasks:
            _, _, model_name, _, _, _, _ = task
            if model_name not in model_tasks_grouped:
                model_tasks_grouped[model_name] = []
            model_tasks_grouped[model_name].append(task)

        show_model_task_info(model_tasks_grouped, models_to_run)

        with create_progress() as progress:
            progress_manager = ProgressManager()

            # Set up progress tracking
            overall_task = progress.add_task(
                description=f"[blue]Overall progress for all models (0/{len(model_tasks)})",
                total=len(model_tasks),
            )
            progress_manager.setup_model_progress_tasks(progress, model_tasks_grouped)
            progress_manager.setup_worker_tasks(progress, models_to_run)

            total_concurrency = sum(models_to_run.values())
            completed_count = 0

            with concurrent.futures.ThreadPoolExecutor(
                max_workers=total_concurrency
            ) as executor:
                self._execute_model_tasks_concurrent(
                    executor,
                    progress,
                    progress_manager,
                    model_tasks,
                    model_tasks_grouped,
                    models_to_run,
                    overall_task,
                    completed_count,
                    evaluation_data,
                    output_file_path,
                )

    def _execute_model_tasks_concurrent(
        self,
        executor,
        progress,
        progress_manager,
        model_tasks,
        model_tasks_grouped,
        models_to_run,
        overall_task,
        completed_count,
        evaluation_data,
        output_file_path,
    ):
        """Execute model tasks concurrently with proper worker management."""
        future_to_info = {}
        running_tasks = 0

        # Create separate pending task queues for each model
        pending_tasks_by_model = {}
        for task_idx, task in enumerate(model_tasks):
            _, _, model_name, _, _, _, _ = task
            if model_name not in pending_tasks_by_model:
                pending_tasks_by_model[model_name] = []
            pending_tasks_by_model[model_name].append((task_idx, task))

        # Submit initial batch of tasks
        for model_name, concurrency in models_to_run.items():
            if model_name in pending_tasks_by_model:
                model_workers = [
                    w_id
                    for w_id, w_info in progress_manager.active_tasks.items()
                    if w_info["model_name"] == model_name and not w_info["running"]
                ]

                tasks_to_assign = pending_tasks_by_model[model_name]
                for worker_id in model_workers:
                    if tasks_to_assign and running_tasks < sum(models_to_run.values()):
                        task_idx, task = tasks_to_assign.pop(0)
                        self._submit_model_task(
                            executor,
                            progress,
                            progress_manager,
                            task_idx,
                            task,
                            worker_id,
                            future_to_info,
                        )
                        running_tasks += 1

        # Log initial worker status
        for model_name in models_to_run.keys():
            running_workers = len(
                [
                    w
                    for w in progress_manager.active_tasks.values()
                    if w["model_name"] == model_name and w["running"]
                ]
            )
            log_worker_status(model_name, running_workers)

        # Process completed tasks
        while running_tasks > 0 and not self.shutdown_requested:
            done, not_done = concurrent.futures.wait(
                future_to_info.keys(),
                timeout=0.1,
                return_when=concurrent.futures.FIRST_COMPLETED,
            )

            for future in done:
                try:
                    info = future_to_info.pop(future)
                    worker_id = info["worker_id"]
                    model_name = info["model_name"]

                    # Process result
                    test_case, json_field, model_output, sessionid = future.result()
                    with self.autosave_manager.data_modification_lock:
                        test_case[json_field] = model_output
                        # Save sessionid for MG model
                        if model_name == "MG" and sessionid:
                            test_case["mg_sessionid"] = sessionid

                    # Update progress
                    completed_count += 1
                    self._update_task_progress(
                        progress,
                        progress_manager,
                        worker_id,
                        model_name,
                        completed_count,
                        len(model_tasks),
                        overall_task,
                    )

                    # Submit new task or finish worker
                    worker_model_type = progress_manager.active_tasks[worker_id][
                        "model_name"
                    ]
                    if (
                        worker_model_type in pending_tasks_by_model
                        and pending_tasks_by_model[worker_model_type]
                    ):
                        task_idx, task = pending_tasks_by_model[worker_model_type].pop(
                            0
                        )
                        self._submit_model_task(
                            executor,
                            progress,
                            progress_manager,
                            task_idx,
                            task,
                            worker_id,
                            future_to_info,
                        )
                    else:
                        # No more tasks for this worker, mark as completed
                        running_tasks -= 1
                        progress.update(
                            progress_manager.active_tasks[worker_id]["task_id"],
                            visible=False,
                        )

                    # Periodic save
                    if completed_count % 5 == 0:
                        self.autosave_manager.save_with_lock(output_file_path)
                        console.log(
                            f"[dim]Progress saved after {completed_count} tasks[/dim]"
                        )

                except Exception as exc:
                    self._handle_task_error(
                        exc,
                        future_to_info,
                        progress,
                        progress_manager,
                        future,
                        model_tasks,
                        pending_tasks_by_model,
                        running_tasks,
                        completed_count,
                        len(model_tasks),
                        overall_task,
                        executor,
                    )

    def _submit_model_task(
        self,
        executor,
        progress,
        progress_manager,
        task_idx,
        task,
        worker_id,
        future_to_info,
    ):
        """Submit a model task to a worker."""
        worker_info = progress_manager.active_tasks[worker_id]
        worker_task_id = worker_info["task_id"]
        model_name = task[2]  # model_name from task tuple

        # Extract case_id for display - try to get a short identifier
        case_info = task[4]  # case_info is at index 4
        case_id = "Unknown"
        if isinstance(case_info, dict):
            # Try different fields for case identification
            case_identifier = case_info.get("输入 case") or case_info.get(
                "输入case", ""
            )
            if case_identifier:
                case_id = (
                    case_identifier[:30] + "..."
                    if len(case_identifier) > 30
                    else case_identifier
                )

        task_desc = f"[{get_model_color(model_name)}]{model_name} Worker {worker_info['model_worker_id']}: {case_id}"
        progress.update(
            worker_task_id, description=task_desc, visible=True, completed=0
        )
        progress_manager.active_tasks[worker_id]["running"] = True

        # Submit task with progress ID
        # task format: (test_case, input_prompt, model_name, kaodian_info, case_info, task_id, progress)
        task_with_progress = (*task[:5], worker_task_id, progress)
        future = executor.submit(
            self.task_processor.process_model_task, task_with_progress
        )
        future_to_info[future] = {
            "task_idx": task_idx,
            "worker_id": worker_id,
            "model_name": model_name,
        }

    def _update_task_progress(
        self,
        progress,
        progress_manager,
        worker_id,
        model_name,
        completed_count,
        total_tasks,
        overall_task,
    ):
        """Update progress for a completed task."""
        worker_task_id = progress_manager.active_tasks[worker_id]["task_id"]
        progress.update(
            worker_task_id,
            completed=1,
            description=f"[{get_model_color(model_name)}]{model_name} completed",
        )
        progress.update(
            overall_task,
            completed=completed_count,
            description=f"[blue]Overall progress for all models ({completed_count}/{total_tasks})",
        )
        progress_manager.update_model_progress(progress, model_name)
        progress_manager.active_tasks[worker_id]["running"] = False

    def _handle_task_error(
        self,
        exc,
        future_to_info,
        progress,
        progress_manager,
        future,
        model_tasks,
        pending_tasks_by_model,
        running_tasks,
        completed_count,
        total_tasks,
        overall_task,
        executor,
    ):
        """Handle errors in task execution."""
        info = future_to_info.pop(future)
        worker_id = info["worker_id"]
        model_name = info["model_name"]
        task_idx = info["task_idx"]
        task = model_tasks[task_idx]

        # Extract kaodian_id and case_id for error logging
        kaodian_info = task[3] if len(task) > 3 else {}  # kaodian_info is at index 3
        case_info = task[4] if len(task) > 4 else {}  # case_info is at index 4

        kaodian_id = "Unknown"
        if isinstance(kaodian_info, dict):
            kaodian_id = kaodian_info.get("编号", "Unknown")

        case_id = "Unknown"
        if isinstance(case_info, dict):
            case_identifier = case_info.get("输入 case") or case_info.get(
                "输入case", ""
            )
            if case_identifier:
                case_id = (
                    case_identifier[:30] + "..."
                    if len(case_identifier) > 30
                    else case_identifier
                )

        # Log error
        error_msg = f"Error processing model {model_name} for 考点 {kaodian_id}, Case {case_id}: {exc}"
        console.print(f"[bold red]Error:[/bold red] {error_msg}")

        # Update progress and continue
        self._update_task_progress(
            progress,
            progress_manager,
            worker_id,
            model_name,
            completed_count + 1,
            total_tasks,
            overall_task,
        )

    def process_evaluation_file(
        self,
        json_file_path: str,
        models_to_run: dict,
        output_file_path: str,
        run_vs_eval_tasks: list = None,
        vs_model: str = "deepseek-r1",
        vs_concurrency: int = 1,
        resume_mode: bool = False,
        auto_save_interval: int = None,
        max_backups: int = 5,
        verbose: bool = False,
        no_population: bool = False,
        eval_shuffle: bool = False,
    ):
        """Main method to process the evaluation file."""

        # Initialize task processor with no_population parameter
        self.task_processor = TaskProcessor(no_population)

        # Load data
        evaluation_data = self.load_evaluation_data(json_file_path)
        if evaluation_data is None:
            return

        # Shuffle data if requested
        if eval_shuffle:
            console.print(
                "[bold blue]Shuffling kaodian items and test cases for randomized processing order...[/bold blue]"
            )
            random.shuffle(evaluation_data)

            # Also shuffle test cases within each kaodian item
            for kaodian_item in evaluation_data:
                if isinstance(kaodian_item.get("设计的考题内容"), dict) and isinstance(
                    kaodian_item["设计的考题内容"].get("最具代表性的测试case"), list
                ):
                    random.shuffle(
                        kaodian_item["设计的考题内容"]["最具代表性的测试case"]
                    )

            console.print("[bold green]Data shuffled successfully![/bold green]")

        # Set up auto-save
        self.autosave_manager.set_data(evaluation_data, output_file_path)
        self.autosave_manager.max_backups = max_backups
        if auto_save_interval:
            self.autosave_manager.start_auto_save_timer(auto_save_interval)

        # Show processing info
        show_processing_info(
            json_file_path,
            models_to_run,
            run_vs_eval_tasks,
            vs_model,
            vs_concurrency,
            resume_mode,
        )

        # Collect tasks
        model_tasks, vs_tasks, skipped_model_tasks, skipped_vs_tasks, total_kaodian = (
            self.collect_tasks(
                evaluation_data, models_to_run, run_vs_eval_tasks, resume_mode, verbose
            )
        )

        # Show summary
        summary_table = create_summary_table(
            total_kaodian,
            len(model_tasks),
            len(vs_tasks),
            skipped_model_tasks,
            skipped_vs_tasks,
            resume_mode,
        )
        console.print(summary_table)

        # Execute model tasks
        if not self.shutdown_requested:
            self.execute_model_tasks(
                model_tasks, models_to_run, evaluation_data, output_file_path
            )

        # Execute VS tasks (simplified version)
        if vs_tasks and not self.shutdown_requested:
            self._execute_vs_tasks(
                vs_tasks, vs_model, vs_concurrency, evaluation_data, output_file_path
            )

        # Final save
        if not self.shutdown_requested:
            try:
                self.autosave_manager.save_with_lock(output_file_path)
                console.print(
                    Panel(
                        f"[bold green]Processing complete. Updated data saved to:[/bold green] {output_file_path}",
                        style="green",
                    )
                )
            except Exception as e:
                console.print(
                    f"[bold red]Error saving updated JSON to {output_file_path}:[/bold red] {str(e)}"
                )
        else:
            console.print(
                "[yellow]Processing was interrupted. Partial results have been saved.[/yellow]"
            )

        self.autosave_manager.stop_auto_save_timer()

    def _execute_vs_tasks(
        self, vs_tasks, vs_model, vs_concurrency, evaluation_data, output_file_path
    ):
        """Execute VS evaluation tasks with concurrent processing."""
        console.print(
            Panel(
                f"[bold]Executing {len(vs_tasks)} VS evaluation tasks with concurrency {vs_concurrency}[/bold]",
                style="blue",
            )
        )

        with create_progress() as progress:
            overall_task = progress.add_task(
                description=f"[blue]Overall VS evaluation progress (0/{len(vs_tasks)})",
                total=len(vs_tasks),
            )

            # Create worker progress bars
            worker_tasks = []
            for i in range(min(vs_concurrency, len(vs_tasks))):
                task_id = progress.add_task(
                    description=f"[magenta]VS Worker {i + 1}/{vs_concurrency}",
                    total=1,
                    visible=False,
                )
                worker_tasks.append(task_id)

            # Execute VS tasks concurrently
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=vs_concurrency
            ) as executor:
                future_to_info = {}
                completed_count = 0

                # Submit initial batch of tasks
                for i, vs_task in enumerate(vs_tasks[:vs_concurrency]):
                    if self.shutdown_requested:
                        break

                    worker_id = i % vs_concurrency
                    task_id = worker_tasks[worker_id]

                    # Update vs_task with vs_model and add progress info
                    # vs_task format: (kaodian_item, test_case, vs_pair, None, kaodian_id, case_id, None, None)
                    # Replace the None at position 3 with vs_model, and replace the two None at the end with task_id, progress
                    vs_task_with_progress = (
                        vs_task[0],
                        vs_task[1],
                        vs_task[2],
                        vs_model,
                        vs_task[4],
                        vs_task[5],
                        task_id,
                        progress,
                    )

                    # Update worker description
                    vs_task[4] if len(vs_task) > 4 else "Unknown"
                    case_id = vs_task[5] if len(vs_task) > 5 else "Unknown"
                    task_desc = f"[magenta]VS Worker {worker_id + 1}/{vs_concurrency}: Case {case_id}"
                    progress.update(task_id, description=task_desc, visible=True)

                    future = executor.submit(
                        self.task_processor.process_vs_task, vs_task_with_progress
                    )
                    future_to_info[future] = {
                        "task_idx": i,
                        "worker_id": worker_id,
                        "task_id": task_id,
                    }

                # Process completed tasks and submit new ones
                vs_tasks[vs_concurrency:]
                next_task_idx = vs_concurrency

                while future_to_info and not self.shutdown_requested:
                    done, not_done = concurrent.futures.wait(
                        future_to_info.keys(),
                        timeout=0.1,
                        return_when=concurrent.futures.FIRST_COMPLETED,
                    )

                    for future in done:
                        try:
                            info = future_to_info.pop(future)
                            worker_id = info["worker_id"]
                            task_id = info["task_id"]

                            # Process result
                            test_case, vs_field, result, pairwise_results = (
                                future.result()
                            )

                            if result:
                                with self.autosave_manager.data_modification_lock:
                                    test_case[vs_field] = result

                                    # Also add any extracted pairwise results
                                    for (
                                        pairwise_field,
                                        pairwise_result,
                                    ) in pairwise_results.items():
                                        test_case[pairwise_field] = pairwise_result

                            # Update progress
                            completed_count += 1
                            progress.update(
                                task_id,
                                completed=1,
                                description=f"[magenta]VS Worker {worker_id + 1} completed",
                            )
                            progress.update(
                                overall_task,
                                completed=completed_count,
                                description=f"[blue]Overall VS evaluation progress ({completed_count}/{len(vs_tasks)})",
                            )

                            # Submit next task if available
                            if next_task_idx < len(vs_tasks):
                                vs_task = vs_tasks[next_task_idx]
                                vs_task_with_progress = (
                                    vs_task[0],
                                    vs_task[1],
                                    vs_task[2],
                                    vs_model,
                                    vs_task[4],
                                    vs_task[5],
                                    task_id,
                                    progress,
                                )

                                # Update worker description
                                (vs_task[4] if len(vs_task) > 4 else "Unknown")
                                case_id = vs_task[5] if len(vs_task) > 5 else "Unknown"
                                task_desc = f"[magenta]VS Worker {worker_id + 1}/{vs_concurrency}: Case {case_id}"
                                progress.update(
                                    task_id, description=task_desc, completed=0
                                )

                                future = executor.submit(
                                    self.task_processor.process_vs_task,
                                    vs_task_with_progress,
                                )
                                future_to_info[future] = {
                                    "task_idx": next_task_idx,
                                    "worker_id": worker_id,
                                    "task_id": task_id,
                                }
                                next_task_idx += 1
                            else:
                                # No more tasks, hide this worker
                                progress.update(task_id, visible=False)

                            # Periodic save
                            if completed_count % 5 == 0:
                                self.autosave_manager.save_with_lock(output_file_path)
                                console.log(
                                    f"[dim]VS progress saved after {completed_count} tasks[/dim]"
                                )

                        except Exception as exc:
                            info = future_to_info.pop(future)
                            worker_id = info["worker_id"]
                            task_id = info["task_id"]
                            task_idx = info["task_idx"]

                            # Log error
                            error_msg = f"Error processing VS task {task_idx}: {exc}"
                            console.print(f"[bold red]VS Error:[/bold red] {error_msg}")

                            # Update progress and continue
                            completed_count += 1
                            progress.update(
                                task_id,
                                completed=1,
                                description=f"[red]VS Worker {worker_id + 1} error",
                            )
                            progress.update(
                                overall_task,
                                completed=completed_count,
                                description=f"[blue]Overall VS evaluation progress ({completed_count}/{len(vs_tasks)})",
                            )

                # Hide remaining worker progress bars
                for i, task_id in enumerate(worker_tasks):
                    progress.update(task_id, visible=False)
