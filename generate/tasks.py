from config import M2K
from models import LLMClient
import json


class TaskProcessor:
    """Handles task processing for model evaluations and VS comparisons."""

    def __init__(self, no_population=False):
        self.llm_client = LLMClient()
        self.no_population = no_population

    def _models_match(self, model_name, display_name):
        """
        Check if a model name matches a display name, handling special cases.

        Args:
            model_name: The model name from the command line (e.g., "deepseek-r1")
            display_name: The display name from the grouped result (e.g., "ds")

        Returns:
            True if they match, False otherwise
        """
        model_upper = model_name.upper()
        display_upper = display_name.upper()

        # Direct match
        if model_upper == display_upper:
            return True

        # Substring match (either direction)
        if model_upper in display_upper or display_upper in model_upper:
            return True

        # Special mappings for common model name variations
        model_mappings = {
            "DEEPSEEK-R1": ["DS", "DEEPSEEK", "DEEPSEEK-R1"],
            "DEEPSEEK": ["DS", "DEEPSEEK-R1"],
            "DS": ["DEEPSEEK", "DEEPSEEK-R1"],
            "MG": ["MG", "MEDGPT"],
            "CLAUDE": ["CLAUDE", "CLAUDE-3", "CLAUDE3"],
            "QWEN": ["QWEN", "QWEN2", "QWEN-2"],
            "GEMINI": ["GEMINI", "GEMINI-PRO", "GEMINIPRO"],
            "O3": ["O3", "GPT-O3", "OPENAI-O3"],
            "MGPLUS": ["MGPLUS", "MG-PLUS", "MG+"],
        }

        # Check if model_name maps to display_name
        if model_upper in model_mappings:
            if display_upper in model_mappings[model_upper]:
                return True

        # Check reverse mapping
        if display_upper in model_mappings:
            if model_upper in model_mappings[display_upper]:
                return True

        # Additional special cases
        special_cases = [
            # DeepSeek variations
            ("DEEPSEEK-R1", "DS"),
            ("DEEPSEEK", "DS"),
            ("DS", "DEEPSEEK"),
            ("DS", "DEEPSEEK-R1"),
            # MG variations
            ("MG", "MEDGPT"),
            ("MEDGPT", "MG"),
            # Claude variations
            ("CLAUDE", "CLAUDE-3"),
            ("CLAUDE-3", "CLAUDE"),
            # Qwen variations
            ("QWEN", "QWEN2"),
            ("QWEN2", "QWEN"),
        ]

        for case1, case2 in special_cases:
            if (model_upper == case1 and display_upper == case2) or (
                model_upper == case2 and display_upper == case1
            ):
                return True

        return False

    def extract_pairwise_from_grouped(self, grouped_result, model_list):
        """
        Extract pairwise comparison results from a grouped evaluation result.

        Args:
            grouped_result: The grouped evaluation result (JSON string)
            model_list: List of model names that were evaluated in the grouped result

        Returns:
            Dictionary of pairwise results, where keys are like "model1_vs_model2_eval"
            and values are the extracted pairwise evaluation results
        """
        pairwise_results = {}

        # Early validation
        if not grouped_result or not isinstance(grouped_result, str):
            print(
                f"Warning: Invalid grouped_result input: {type(grouped_result)} - {repr(grouped_result[:100] if grouped_result else 'None')}"
            )
            return pairwise_results

        # Strip whitespace and check if empty
        grouped_result = grouped_result.strip()
        if not grouped_result:
            print("Warning: Empty grouped evaluation result after stripping whitespace")
            return pairwise_results

        # Handle markdown code blocks (common in model outputs)
        if grouped_result.startswith("```json"):
            # Extract JSON from markdown code block
            lines = grouped_result.split("\n")
            json_lines = []
            in_json_block = False
            for line in lines:
                if line.strip() == "```json":
                    in_json_block = True
                    continue
                elif line.strip() == "```" and in_json_block:
                    break
                elif in_json_block:
                    json_lines.append(line)
            grouped_result = "\n".join(json_lines).strip()
        elif grouped_result.startswith("```"):
            # Handle generic code block
            lines = grouped_result.split("\n")
            if (
                len(lines) > 2
                and lines[0].strip().startswith("```")
                and lines[-1].strip() == "```"
            ):
                grouped_result = "\n".join(lines[1:-1]).strip()

        # Check if empty after markdown processing
        if not grouped_result:
            print("Warning: Empty grouped evaluation result after markdown processing")
            return pairwise_results

        # Check if it looks like JSON (basic validation)
        if not (grouped_result.startswith("{") and grouped_result.endswith("}")):
            print(
                f"Warning: Grouped result doesn't appear to be JSON format. First 100 chars: {repr(grouped_result[:100])}"
            )
            return pairwise_results

        try:
            # Parse the grouped result
            grouped_data = json.loads(grouped_result)

            # Validate structure
            if not isinstance(grouped_data, dict):
                print(
                    f"Warning: Parsed grouped result is not a dictionary: {type(grouped_data)}"
                )
                return pairwise_results

            # Extract model results
            model_results = {}
            if "各受试模型判断结果" in grouped_data:
                model_results_list = grouped_data["各受试模型判断结果"]
                if not isinstance(model_results_list, list):
                    print(
                        f"Warning: '各受试模型判断结果' is not a list: {type(model_results_list)}"
                    )
                    return pairwise_results

                for model_result in model_results_list:
                    if isinstance(model_result, dict):
                        model_name = model_result.get("受试模型名称", "")
                        if model_name:
                            model_results[model_name] = model_result
            else:
                print("Warning: No '各受试模型判断结果' found in grouped data")
                return pairwise_results

            if not model_results:
                print("Warning: No valid model results found in grouped evaluation")
                return pairwise_results

            # Generate pairwise combinations only with MG as the first model
            mg_display = None

            # Find MG's display name in the grouped result
            for display_name in model_results.keys():
                if "MG" in display_name.upper():
                    mg_display = display_name
                    break

            if not mg_display:
                print(
                    f"Warning: MG model not found in grouped results. Available models: {list(model_results.keys())}"
                )
                return pairwise_results

            if mg_display in model_results:
                # Generate MG vs other models
                for other_model in model_list:
                    if other_model.upper() == "MG":
                        continue  # Skip MG vs MG

                    # Find the other model's display name
                    other_display = None
                    for display_name in model_results.keys():
                        # Handle special cases for model name matching
                        if self._models_match(other_model, display_name):
                            other_display = display_name
                            break

                    if other_display and other_display in model_results:
                        try:
                            # Create pairwise result in the correct format
                            mg_result = model_results[mg_display]
                            other_result = model_results[other_display]

                            pairwise_data = {
                                "考点评估类型": grouped_data.get("考点评估类型", ""),
                                "MG判断结果": mg_result.get("判断结果", []),
                                "MG结果分析": mg_result.get("结果分析", ""),
                                f"{other_display}判断结果": other_result.get(
                                    "判断结果", []
                                ),
                                f"{other_display}结果分析": other_result.get(
                                    "结果分析", ""
                                ),
                                "MG问题分析与改进建议": mg_result.get(
                                    "问题与改进建议", ""
                                ),
                            }

                            # Convert to JSON string
                            pairwise_result = json.dumps(
                                pairwise_data, ensure_ascii=False, indent=2
                            )

                            # Generate field name (MG_vs_other_eval)
                            field_name = f"MG_vs_{other_model}_eval"
                            pairwise_results[field_name] = pairwise_result

                        except Exception as e:
                            print(
                                f"Warning: Failed to create pairwise result for MG vs {other_model}: {e}"
                            )
                    else:
                        print(
                            f"Warning: Model {other_model} not found in grouped results for pairwise extraction"
                        )

        except json.JSONDecodeError as e:
            print(f"Warning: JSON decode error in grouped evaluation result: {e}")
            print(f"Problematic JSON (first 200 chars): {repr(grouped_result[:200])}")
        except (KeyError, TypeError, AttributeError) as e:
            print(
                f"Warning: Failed to extract pairwise results from grouped evaluation due to structure error: {e}"
            )
        except Exception as e:
            print(f"Warning: Unexpected error during pairwise extraction: {e}")

        return pairwise_results

    def process_model_task(self, task_data):
        """
        Process a single model task for concurrent execution.

        Args:
            task_data: Tuple containing (test_case, input_prompt, model_name, kaodian_info, case_info, task_id, progress)

        Returns:
            Tuple of (test_case, json_field, model_output, sessionid) with the results
        """
        (
            test_case,
            input_prompt,
            model_name,
            kaodian_info,
            case_info,
            task_id,
            progress,
        ) = task_data
        json_field = M2K.get(model_name, model_name)

        # Update progress in a more concise way (only if progress is not None)
        if progress and task_id is not None:
            progress.update(task_id, description="Processing...")

        # Get model output with sessionid support
        model_output, sessionid = self.llm_client.get_llm_output(
            input_prompt,
            model_name,
            kaodian_info,
            case_info,
            task_id,
            progress,
            verbose=False,
        )

        return test_case, json_field, model_output, sessionid

    def process_vs_task(self, task_data):
        """
        Process a single VS evaluation task for concurrent execution.

        Args:
            task_data: Tuple containing (kaodian_item, test_case, vs_pair, vs_model, kaodian_id, case_id, [task_id, progress])

        Returns:
            Tuple of (test_case, vs_field, result, pairwise_results) with the evaluation results
        """
        # Handle both old and new parameter formats
        if len(task_data) >= 8:
            (
                kaodian_item,
                test_case,
                vs_pair,
                vs_model,
                kaodian_id,
                case_id,
                task_id,
                progress,
            ) = task_data
        elif len(task_data) >= 6:
            kaodian_item, test_case, vs_pair, vs_model, kaodian_id, case_id = task_data[
                :6
            ]
            task_id = None
            progress = None
        else:
            raise ValueError(
                f"Invalid task_data format: expected at least 6 elements, got {len(task_data)}"
            )

        # Generate appropriate field name based on VS mode
        if vs_pair[0] == "grouped":
            # For grouped evaluation, create a field name that includes all models
            model_names = "_".join(vs_pair[1])
            vs_field = f"grouped_{model_names}_eval"
        else:
            # Traditional pairwise field name
            vs_field = f"{vs_pair[0]}_vs_{vs_pair[1]}_eval"

        # Update progress in a more concise way (only if progress is not None)
        if progress and task_id is not None:
            progress.update(task_id, description="Processing VS evaluation...")

        # Run VS evaluation
        result = self.llm_client.run_vs_eval(
            kaodian_item,
            test_case,
            vs_pair,
            vs_model,
            task_id,
            progress,
            verbose=False,
            no_population=self.no_population,
        )

        # Extract pairwise results if this is a grouped evaluation
        pairwise_results = {}
        if result and vs_pair[0] == "grouped":
            pairwise_results = self.extract_pairwise_from_grouped(result, vs_pair[1])

        return test_case, vs_field, result, pairwise_results
