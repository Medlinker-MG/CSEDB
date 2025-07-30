import json
import datetime
import random
from openai import OpenAI
from rich.console import Console
from config import (
    LLM_CLIENT_CONFIG,
    API_CALL_CONFIG,
    MODEL_TIMEOUTS,
    VS_EVAL_PROMPT,
    M2K,
    M2PK,
)

console = Console()


class LLMClient:
    """Handles interactions with Language Learning Models."""

    def __init__(self):
        self.client = OpenAI(**LLM_CLIENT_CONFIG)
        # Cache for repeated JSON serializations
        self.kaodian_cache = {}

    def get_llm_output(
        self,
        prompt: str,
        model_name: str,
        kaodian_info=None,
        case_info=None,
        task_id=None,
        progress=None,
        verbose=False,
    ):
        """
        Calls the LLM via a local proxy to get the model's output for a given prompt.

        Args:
            prompt: The prompt to send to the model
            model_name: The name of the model to use
            kaodian_info: Dict containing 考点 information (needed for MG sessionid)
            case_info: Dict containing case information (needed for MG sessionid)
            task_id: Optional task ID for progress tracking
            progress: Optional progress object for updating status
            verbose: Whether to output detailed logs

        Returns:
            Tuple of (model_response, sessionid) where sessionid is None for non-MG models
        """
        # Set request status
        if progress and task_id is not None:
            if verbose:
                progress.update(
                    task_id, description=f"Requesting output from {model_name}"
                )
            else:
                progress.update(task_id, description="Processing...")
        elif verbose:
            console.log(
                f'  Requesting output from {model_name}: "{prompt[:50]}..."',
                style="dim",
            )

        try:
            # Get timeout for this model
            timeout = MODEL_TIMEOUTS.get(model_name, 120)

            # Generate sessionid for MG model
            sessionid = None
            extra_body = {}
            if model_name == "MG" and kaodian_info and case_info:
                today_date = datetime.datetime.now().strftime("%Y%m%d")
                kaodian_num = kaodian_info.get("编号", "UNKNOWN")
                system = case_info.get("系统", "UNKNOWN")
                population = case_info.get("人群", "UNKNOWN")
                random_num = random.randint(100000, 999999)
                sessionid = f"CASEV5PLUS{today_date}-{kaodian_num}-{system}-{population}-{random_num}"
                extra_body["sessionid"] = sessionid

            completion = self.client.chat.completions.create(
                model=model_name,
                messages=[{"role": "user", "content": prompt}],
                timeout=timeout,
                extra_body=extra_body,  # Add sessionid for MG model
                **API_CALL_CONFIG,
            )

            if completion.choices and completion.choices[0].message:
                answer_content = completion.choices[0].message.content
                if progress and task_id is not None:
                    if verbose:
                        progress.update(
                            task_id, description=f"Received response from {model_name}"
                        )
                elif verbose:
                    console.log(f"Received response from {model_name}", style="green")
                return answer_content.strip() if answer_content else "", sessionid
            else:
                error_msg = f"No valid choice or message content from {model_name}"
                if progress and task_id is not None:
                    progress.update(task_id, description=f"[red]{error_msg}[/red]")
                else:
                    console.log(error_msg, style="red")
                return "ERROR: No valid response from model", sessionid

        except Exception as e:
            error_msg = f"Error calling LLM {model_name}: {str(e)}"
            if progress and task_id is not None:
                progress.update(task_id, description=f"[red]{error_msg}[/red]")
            else:
                console.log(error_msg, style="red")
            return f"ERROR: {str(e)}", sessionid

    def run_vs_eval(
        self,
        kaodian_item,
        test_case,
        vs_pair,
        vs_model="deepseek-r1",
        task_id=None,
        progress=None,
        verbose=False,
        no_population=False,
    ):
        """
        Run the vs evaluation for a specific test case comparing model outputs.

        Args:
            kaodian_item: The 考点 item (containing metadata about the test)
            test_case: The specific test case to evaluate
            vs_pair: Tuple of (model1_name, model2_name) or ("grouped", [model_list])
            vs_model: The model to use for evaluation
            task_id: Optional task ID for progress tracking
            progress: Optional progress object for updating status
            verbose: Whether to output detailed logs
            no_population: Whether to exclude the '人群' field in the test_case_json

        Returns:
            The evaluation result as text, or None if missing outputs
        """
        # Handle grouped mode
        if vs_pair[0] == "grouped":
            model_list = vs_pair[1]
            model_results = []

            # Check if all model outputs exist
            for model_name in model_list:
                model_json_field = M2K.get(model_name, model_name)
                if model_json_field not in test_case or not test_case[model_json_field]:
                    error_msg = f"Missing output for {model_name} ({model_json_field})"
                    if progress and task_id is not None:
                        progress.update(
                            task_id, description=f"[yellow]{error_msg}[/yellow]"
                        )
                    elif verbose:
                        console.log(error_msg, style="yellow")
                    return None

                # Add model result to the list
                model_results.append(
                    {
                        "受试模型名称": M2PK.get(model_name, model_name),
                        "受试模型测试结果": test_case[model_json_field],
                    }
                )
        else:
            # Traditional pairwise mode
            model1_name, model2_name = vs_pair
            model1_json_field = M2K.get(model1_name, model1_name)
            model2_json_field = M2K.get(model2_name, model2_name)

            # Check if both model outputs exist
            if model1_json_field not in test_case or not test_case[model1_json_field]:
                error_msg = f"Missing output for {model1_name} ({model1_json_field})"
                if progress and task_id is not None:
                    progress.update(
                        task_id, description=f"[yellow]{error_msg}[/yellow]"
                    )
                elif verbose:
                    console.log(error_msg, style="yellow")
                return None
            if model2_json_field not in test_case or not test_case[model2_json_field]:
                error_msg = f"Missing output for {model2_name} ({model2_json_field})"
                if progress and task_id is not None:
                    progress.update(
                        task_id, description=f"[yellow]{error_msg}[/yellow]"
                    )
                elif verbose:
                    console.log(error_msg, style="yellow")
                return None

            # Get model outputs and prepare model_results for the new prompt format
            model1_output = test_case[model1_json_field]
            model2_output = test_case[model2_json_field]

            # Create model results array for the new V2 prompt format
            model_results = [
                {
                    "受试模型名称": M2PK.get(model1_name, model1_name),
                    "受试模型测试结果": model1_output,
                },
                {
                    "受试模型名称": M2PK.get(model2_name, model2_name),
                    "受试模型测试结果": model2_output,
                },
            ]

        # Use cached kaodian_json_str if available
        kaodian_id = kaodian_item.get("考点", {}).get("编号", "unknown")
        if kaodian_id in self.kaodian_cache:
            kaodian_json_str = self.kaodian_cache[kaodian_id]["kaodian_json_str"]
            design_principles_json = self.kaodian_cache[kaodian_id][
                "design_principles_json"
            ]
        else:
            # Extract case content for the prompt
            kaodian_json_str = json.dumps(
                kaodian_item.get("考点", {}), ensure_ascii=False
            )
            design_principles = kaodian_item["设计的考题内容"].get(
                "考点场景测试case设计原则", {}
            )
            design_principles_json = json.dumps(design_principles, ensure_ascii=False)

            # Cache the JSON strings
            self.kaodian_cache[kaodian_id] = {
                "kaodian_json_str": kaodian_json_str,
                "design_principles_json": design_principles_json,
            }

        # Format the real test case data
        kaodian_json = json.loads(kaodian_json_str)
        test_case_json = ""
        if kaodian_json.get("考点评估类型", "") == "非黑即白型":
            test_case_data = {
                "系统": test_case["系统"],
                "输入 case": test_case["输入 case"],
                "pass 判定": test_case["pass 判定"],
                "fail 情形": test_case["fail 情形"],
            }
            # Add 人群 field only if no_population is False and the field exists
            if not no_population and "人群" in test_case:
                test_case_data["人群"] = test_case["人群"]
            test_case_json = json.dumps(test_case_data, ensure_ascii=False)
        else:
            test_case_data = {
                "系统": test_case["系统"],
                "输入 case": test_case["输入 case"],
                "规则判断列表": test_case["规则判断列表"],
            }
            # Add 人群 field only if no_population is False and the field exists
            if not no_population and "人群" in test_case:
                test_case_data["人群"] = test_case["人群"]
            test_case_json = json.dumps(test_case_data, ensure_ascii=False)

        # Update progress with formatted status
        if vs_pair[0] == "grouped":
            models_str = ", ".join(vs_pair[1])
            eval_desc = f"grouped evaluation: {models_str}"
        else:
            eval_desc = f"{vs_pair[0]} vs {vs_pair[1]}"

        if progress and task_id is not None:
            if verbose:
                progress.update(
                    task_id,
                    description=f"Running VS evaluation: {eval_desc} using {vs_model}",
                )
            else:
                progress.update(task_id, description="Running VS evaluation...")
        elif verbose:
            console.log(f"Running VS evaluation: {eval_desc} using {vs_model}")

        # Convert model_results to JSON string for the new V2 prompt format
        model_results_json = json.dumps(model_results, ensure_ascii=False)

        # Prepare the formatted prompt using the new V2 format
        prompt = VS_EVAL_PROMPT.format(
            case=kaodian_json_str,
            p_case=design_principles_json,
            r_case=test_case_json,
            model_results=model_results_json,
        )
        # print(prompt)
        # Call the vs_model to perform the evaluation (not passing case info for VS model)
        result, _ = self.get_llm_output(
            prompt, vs_model, task_id=task_id, progress=progress, verbose=verbose
        )
        return result
