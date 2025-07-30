uv run --active ./main.py --json_file ./test_sampled.json --models claude 2 o3 2 gemini 2 qwen 2 deepseek-r1 2 MG 2 --resume --run_vs --vs_pairs MG:claude MG:qwen MG:o3 MG:gemini MG:deepseek-r1 --vs_concurrency 1 --vs_mode grouped --vs_model deepseek-r1-old --save_interval 30min --no_population --eval_shuffle

