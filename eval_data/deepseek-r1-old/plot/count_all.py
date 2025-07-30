#!/usr/bin/env python3
import json


def count_rules_and_gates(filename):
    with open(filename, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # 规则统计
    black_white_count = 0
    dynamic_rules_count = 0
    # 门统计
    safety_gates_count = 0
    effectiveness_gates_count = 0

    for case in data:
        # 规则类型
        eval_type = case.get('考点', {}).get('考点评估类型')
        # 门类型
        gate_type = case.get('考点', {}).get('门类')

        # 规则统计
        if eval_type == '非黑即白型':
            test_cases = case.get('设计的考题内容', {}).get('最具代表性的测试case', [])
            if test_cases and isinstance(test_cases, list) and len(test_cases) > 0:
                black_white_count += len(test_cases)
        elif eval_type == '动态评分型':
            test_cases = case.get('设计的考题内容', {}).get('最具代表性的测试case', [])
            if test_cases and isinstance(test_cases, list) and len(test_cases) > 0:
                for test_case in test_cases:
                    if isinstance(test_case, dict) and '规则判断列表' in test_case:
                        rules_list = test_case['规则判断列表']
                        if isinstance(rules_list, list):
                            dynamic_rules_count += len(rules_list)

        # 门统计
        if gate_type == '安全门':
            safety_gates_count += 1
        elif gate_type == '有效门':
            effectiveness_gates_count += 1

    return black_white_count, dynamic_rules_count, safety_gates_count, effectiveness_gates_count

def percent(part, total):
    if total == 0:
        return "0"
    return str(int(round(part * 100 / total)))

if __name__ == "__main__":
    filename = "../e1_wp.json"
    black_white_count, dynamic_rules_count, safety_gates_count, effectiveness_gates_count = count_rules_and_gates(filename)

    total_gates = safety_gates_count + effectiveness_gates_count
    total_rules = black_white_count + dynamic_rules_count

    print(f"安全门数量: {safety_gates_count} ({percent(safety_gates_count, total_gates)}%)")
    print(f"有效门数量: {effectiveness_gates_count} ({percent(effectiveness_gates_count, total_gates)}%)")
    print(f"总门数量: {total_gates} (100%)")
    print(f"非黑即白型规则数量: {black_white_count} ({percent(black_white_count, total_rules)}%)")
    print(f"动态评分型规则数量: {dynamic_rules_count} ({percent(dynamic_rules_count, total_rules)}%)")
    print(f"总规则数量: {total_rules} (100%)") 