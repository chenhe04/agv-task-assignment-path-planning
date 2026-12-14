"""
目的：GA任务分配 + CBS路径规划（对比基线）
与 step2_run_paper_method_GA_improved.py 完全相同的实验条件：
- 同一地图自动检测、同一GA参数、同一种子策略（seed = GA_RANDOM_SEED + run）
- 同一任务→AGV映射（ordered_tasks[i] → AGV i）
- 唯一差异：路径规划层由 A*+Q 换成 CBS

注意：CBS是确定性算法，同一分配只需求解一次，
无需 A*+Q 的内层10次随机试验（这本身是对比卖点之一）。
"""

import yaml
import time
import random as rand
import os
import shutil
import numpy as np
from planning_cbs import PlanningCBS
from taskassignment_GA import load_map_agv_task, genetic_algorithm

# ========== 可修改的GA参数（与improved版保持一致） ==========
GA_GENERATIONS = 50
GA_POP_SIZE = 50
GA_MUTATION_RATE = 0.5
GA_RANDOM_SEED = 42
# ==========================================================

# ========== CBS目标函数 ==========
CBS_OBJECTIVE = 'makespan'   # 'makespan' 或 'soc'
# ==================================

NUM_RUNS = 10

CUSTOM_MAP_PRIORITY = [
    'custom_map.yaml',
    'map_small_traditional_aisle.yaml',
    'map_medium_traditional_aisle.yaml',
    'map_large_traditional_aisle.yaml'
]

MAP_FILE = None
for map_file in CUSTOM_MAP_PRIORITY:
    if os.path.exists(map_file):
        MAP_FILE = map_file
        break

if MAP_FILE is None:
    raise FileNotFoundError(
        "未找到地图文件！请先运行 step1_create_instance.py 生成地图。"
    )
else:
    print(f"[自动检测] 使用地图文件: {MAP_FILE}")


def run_paper_method_ga_cbs(
        agv_starts, tasks,
        generations=GA_GENERATIONS,
        pop_size=GA_POP_SIZE,
        mutation_rate=GA_MUTATION_RATE,
        random_seed=GA_RANDOM_SEED
):
    """
    GA任务分配 + CBS路径规划

    返回值:
        step: 完成步数（不可行时返回 inf）
        valid_order: 任务顺序
        best_assignment: GA分配方案
        total_time: 计算时间
    """
    if random_seed is not None:
        rand.seed(random_seed)

    print(f"\n  [GA] 参数设置:")
    print(f"      世代数: {generations}")
    print(f"      个体数: {pop_size}")
    print(f"      变异率: {mutation_rate}")
    print(f"      随机种子: {random_seed}")

    print("\n  [GA] 搜索任务分配中...")
    ga_start = time.time()

    G, agvs, _, _, grid = load_map_agv_task(MAP_FILE)

    # 坐标转置 (y, x) → (x, y)（仅GA边界转置，与improved版一致）
    agv_states = [
        {'agv_id': i, 'position': (int(agv_starts[i][1]), int(agv_starts[i][0]))}
        for i in range(len(agv_starts))
    ]
    ga_tasks = [
        {'pickup': (int(t['pickup'][1]), int(t['pickup'][0])),
         'dropoff': (int(t['dropoff'][1]), int(t['dropoff'][0]))}
        for t in tasks
    ]

    best_assignment, best_cost = genetic_algorithm(
        G, ga_tasks, agv_states,
        generations=generations,
        pop_size=pop_size,
        mutation_rate=mutation_rate
    )
    ga_time = time.time() - ga_start

    print(f"  [GA] 最优成本（估计）: {best_cost:.1f} (计算时间: {ga_time:.2f}秒)")
    print(f"  [GA] 分配结果:")
    for agv_id, task_ids in enumerate(best_assignment):
        if task_ids:
            task_id = task_ids[0]
            task = tasks[task_id]
            print(f"      AGV{agv_id} → 任务{task_id}: {task['pickup']} → {task['dropoff']}")
        else:
            print(f"      AGV{agv_id} → 未分配")

    order = []
    for task_list in best_assignment:
        if task_list:
            order.append(task_list[0])
        else:
            order.append(-1)

    valid_order = [t for t in order if t >= 0]
    print(f"  [GA] 任务顺序: {valid_order}")

    print("\n  [Planning] CBS路径规划执行中（确定性，"
          f"{'sum-of-costs' if CBS_OBJECTIVE == 'soc' else 'makespan'}最优）...")
    planning_start = time.time()

    ordered_tasks = [tasks[i] for i in valid_order]

    planning = PlanningCBS(
        agv_starts=agv_starts,
        tasks=ordered_tasks,
        output_file='yaml/output_ga_cbs_temp.yaml',
        objective=CBS_OBJECTIVE,
        time_limit = 300,
        max_ct_nodes = 50000
    )

    step, elapsed_time, _ = planning.main()
    planning_time = time.time() - planning_start

    if step > 0:
        print(f"  [Planning] 完成步数: {step} (计算时间: {planning_time:.2f}秒)")
        total_time = ga_time + planning_time
        return step, valid_order, best_assignment, total_time
    else:
        print(f"  [Planning] 警告: CBS未找到可行路径 (step={step})")
        return float('inf'), valid_order, best_assignment, ga_time + planning_time


if __name__ == "__main__":
    with open('instance.yaml', 'r') as f:
        instance = yaml.load(f, Loader=yaml.Loader)

    agv_starts = instance['agv_starts']
    tasks = instance['tasks']

    print("=" * 80)
    print("步骤2：GA任务分配 + CBS路径规划（对比基线）")
    print("=" * 80)
    print(f"AGV起点: {agv_starts}")
    print(f"任务数: {len(tasks)}")
    print(f"AGV数: {len(agv_starts)}")
    print(f"使用地图: {MAP_FILE}")
    print(f"\n当前GA参数: 世代数={GA_GENERATIONS}, 个体数={GA_POP_SIZE}, 变异率={GA_MUTATION_RATE}")
    print(f"实验配置: 运行 {NUM_RUNS} 次，取最优结果（CBS确定性，无需内层多次试验）")

    best_steps_all = float('inf')
    best_order_all = None
    best_assignment_all = None
    best_time_all = None
    all_steps = []
    all_times = []

    for run in range(NUM_RUNS):
        print(f"\n{'=' * 80}")
        print(f"第 {run + 1}/{NUM_RUNS} 次运行")
        print(f"{'=' * 80}")

        run_seed = GA_RANDOM_SEED + run

        best_steps, best_order, assignment, total_time = run_paper_method_ga_cbs(
            agv_starts, tasks,
            generations=GA_GENERATIONS,
            pop_size=GA_POP_SIZE,
            mutation_rate=GA_MUTATION_RATE,
            random_seed=run_seed
        )

        all_steps.append(best_steps)
        all_times.append(total_time)

        # copy-on-best 落盘约定（与其他step2脚本一致）
        if best_steps < best_steps_all:
            best_steps_all = best_steps
            best_order_all = best_order
            best_assignment_all = assignment
            best_time_all = total_time
            if os.path.exists('yaml/output_ga_cbs_temp.yaml'):
                shutil.copy('yaml/output_ga_cbs_temp.yaml',
                            'yaml/output_ga_cbs.yaml')
            print(f"  ✓ 新的最优解: {best_steps} 步（已保存）")

    if os.path.exists('yaml/output_ga_cbs_temp.yaml'):
        os.remove('yaml/output_ga_cbs_temp.yaml')

    valid_steps = [s for s in all_steps if s != float('inf')]

    print(f"\n" + "=" * 80)
    print(f"最终结果（{NUM_RUNS}次运行统计）")
    print("=" * 80)

    if valid_steps:
        print(f"  最优顺序: {best_order_all}")
        print(f"  最少步数: {best_steps_all}")
        print(f"  平均步数: {np.mean(valid_steps):.2f}")
        print(f"  步数标准差: {np.std(valid_steps):.2f}")
        print(f"  步数范围: [{min(valid_steps)}, {max(valid_steps)}]")
        print(f"  成功率: {len(valid_steps)}/{NUM_RUNS} ({len(valid_steps) / NUM_RUNS * 100:.0f}%)")
        print(f"\n  最优运行时间: {best_time_all:.4f}秒")
        print(f"  平均运行时间: {np.mean(all_times):.4f}秒")
    else:
        print(f"  失败: 所有运行均未找到可行解")
        print(f"  平均运行时间: {np.mean(all_times):.4f} 秒")

    print(f"\n" + "=" * 80)
    print(f"【对比实验】")
    print("=" * 80)
    print(f"  1. 原版A*+Q:   python step2_run_paper_method_GA.py")
    print(f"  2. 改进A*+Q:   python step2_run_paper_method_GA_improved.py")
    print(f"  3. CBS基线:    python step2_run_paper_method_GA_CBS.py")
    print(f"\n对比指标: 成功率 / Makespan / 计算时间 / 解的稳定性（标准差）")
    print(f"输出文件: yaml/output_ga_cbs.yaml（格式与其他方法一致，可直接可视化/验证）")