"""
动态环境（追加任务）对比实验：原版 planning.py vs 改进版 planning_improved.py
参考三久手法（Planning_Incremental），采用在线任务注入的统一状态机实现

实验口径（与静态 step2_run_paper_method_* 一致）：
- 每个 layout 只用一个固定 TASK_SEED 生成一组追加任务
- 原版与改进版各自运行 RUNS 次（默认10），取最优（最小 makespan）为最终结果
- 种子逻辑：起始播种一次 np.random.seed(seed)，之后各次让随机流自然推进（不逐次重播种）；
  更优即 shutil.copy 保存最优轨迹（同静态 step2 的 trial 循环）

公平性控制：
- 同一组追加任务（单一 TASK_SEED）
- 同一注入时刻 t_add、同一 GA 分配（基于参照静态解在 t_add 的预测位置）
- 两方法共用同一起始随机种子，随机流起点一致
- success_count 仅作内部观测字段，不纳入论文评价指标

所有实验参数见下方"实验参数"全局变量区，直接修改后运行本文件即可。
"""
import yaml
import random
import os
import shutil
import time



import numpy as np
from planning import Planning
from planning_improved import PlanningImproved, _MAP_FILE
from taskassignment_GA import load_map_agv_task, genetic_algorithm

# ===================== 实验参数（直接在此修改）=====================
NUM_ADD = 2          # 追加任务数
T_ADD = 15           # 固定注入时刻（绝对步）；设为 None 则改用 RATIO 比例模式
RATIO = 0.6          # 注入比例（仅当 T_ADD=None 时生效）
RUNS = 10            # 每个方法运行次数，取最优
TASK_SEED = 1      # 追加任务布局种子
GA_SEED = 42         # GA 分配与规划起始随机种子
# ===================================================================

def generate_additional_tasks(instance, n_add, seed):
    """在空闲格上随机生成追加任务（避开障碍、起点、既有任务点）
    坐标系统一为规划器的 [x, y]：空闲格判定为 grid[y][x] == 0
    """
    rng = random.Random(seed)
    grid = instance['grid']
    size = instance['grid_size']
    used = set()
    for p in instance['agv_starts']:
        used.add((p[0], p[1]))
    for t in instance['tasks']:
        used.add((t['pickup'][0], t['pickup'][1]))
        used.add((t['dropoff'][0], t['dropoff'][1]))

    free = [[x, y] for y in range(size) for x in range(size)
            if grid[y][x] == 0 and (x, y) not in used]
    rng.shuffle(free)

    new_tasks = []
    for _ in range(n_add):
        pickup = free.pop()
        dropoff = free.pop()
        used.add((pickup[0], pickup[1]))
        used.add((dropoff[0], dropoff[1]))
        new_tasks.append({'pickup': pickup, 'dropoff': dropoff})
    return new_tasks

def build_events(instance, new_tasks, ratio, ga_seed, fixed_t_add=None):
    """跑参照静态解 → 确定 t_add / 预测位置 → GA 分配 → 生成事件

    fixed_t_add 给定时直接用作注入时刻（忽略 ratio）；否则 t_add=int(ratio*static_step)。
    参照静态解仍用于取 t_add 时刻各 AGV 的预测位置以做 GA 分配。
    """
    agv_starts = instance['agv_starts']
    tasks = instance['tasks']

    ref_file = 'yaml/output_dyn_static_ref.yaml'
    np.random.seed(ga_seed)
    ref = PlanningImproved(agv_starts=agv_starts, tasks=list(tasks),
                           output_file=ref_file)
    static_step, _, _ = ref.main()
    ref_method = 'improved'

    if static_step == 0:
        np.random.seed(ga_seed)
        ref = Planning(agv_starts=agv_starts, tasks=list(tasks),
                       output_file=ref_file)
        static_step, _, _ = ref.main()
        ref_method = 'original'
        if static_step == 0:
            return None

    t_add = fixed_t_add if fixed_t_add is not None else max(1, int(ratio * static_step))
    with open(ref_file, 'r') as f:
        schedule = yaml.load(f, Loader=yaml.Loader)['schedule']

    predicted_positions = []
    for a in range(len(agv_starts)):
        path = schedule[f'agent{a}']
        idx = min(t_add, len(path) - 1)
        predicted_positions.append((path[idx]['x'], path[idx]['y']))

    random.seed(ga_seed)
    G, _, _, _, _ = load_map_agv_task(_MAP_FILE)
    agv_states = [{'agv_id': i, 'position': predicted_positions[i]}
                  for i in range(len(agv_starts))]
    ga_tasks = [{'pickup': (t['pickup'][1], t['pickup'][0]),
                 'dropoff': (t['dropoff'][1], t['dropoff'][0])}
                for t in new_tasks]
    assignment, _ = genetic_algorithm(G, ga_tasks, agv_states,
                                      generations=50, pop_size=50,
                                      mutation_rate=0.5)

    events = []
    assigned = set()
    for a, task_ids in enumerate(assignment):
        for tid in task_ids:
            events.append({'t_add': t_add, 'agent': a, 'task': new_tasks[tid]})
            assigned.add(tid)
    for tid in range(len(new_tasks)):
        if tid not in assigned:
            events.append({'t_add': t_add, 'agent': tid % len(agv_starts),
                           'task': new_tasks[tid]})

    return {'t_add': t_add, 'events': events,
            'ref_static_makespan': static_step, 'ref_method': ref_method}

def run_dynamic(planner_cls, instance, events, seed, output_file, num_runs=10, label=''):
    """对同一组追加任务运行 num_runs 次取最优，种子逻辑与 step2_run_paper_method_GA 一致。

    起始播种一次 np.random.seed(seed)，之后各次不再重播种，让随机流自然推进；
    两方法共用同一起始种子保证公平。每次写临时文件，出现更优解即 shutil.copy
    到正式文件（保存最优轨迹），结束删除临时文件。
    若所有试验均失败（blocking），则把最后一次失败试验的部分轨迹保存到正式文件，
    供可视化调试用（汇总中 makespan 仍记为失败）。
    返回 (最优makespan, 最优那次耗时, 成功次数, 平均耗时)；全部失败返回 (0, 0.0, 0, avg)。
    """
    np.random.seed(seed)
    base, ext = os.path.splitext(output_file)
    temp_file = base + '_temp' + ext

    print(f"\n  [{label}] 路径规划执行中...（运行{num_runs}次取最优）")
    best_step = float('inf')
    best_time = 0.0
    success_count = 0
    all_times = []
    for trial in range(num_runs):
        if os.path.exists(temp_file):
            os.remove(temp_file)
        planning_start = time.time()
        planning = planner_cls(
            agv_starts=instance['agv_starts'],
            tasks=list(instance['tasks']),
            output_file=temp_file,
            task_events=events,
            max_steps=600)
        step, elapsed, _ = planning.main()
        trial_time = time.time() - planning_start
        all_times.append(trial_time)

        if step > 0:
            success_count += 1
            if step < best_step:
                best_step = step
                best_time = trial_time
                shutil.copy(temp_file, output_file)
                print(f"    试验 {trial + 1}/{num_runs}: {step} 步 "
                      f"(时间: {trial_time:.2f}秒) ← 新的最优（已保存）")
            else:
                print(f"    试验 {trial + 1}/{num_runs}: {step} 步 "
                      f"(时间: {trial_time:.2f}秒)")
        else:
            if best_step == float('inf') and os.path.exists(temp_file):
                shutil.copy(temp_file, output_file)
                print(f"    试验 {trial + 1}/{num_runs}: 0 步 (不可行，部分轨迹已暂存)")
            else:
                print(f"    试验 {trial + 1}/{num_runs}: 0 步 (不可行)")

    if os.path.exists(temp_file):
        os.remove(temp_file)

    avg_time = float(np.mean(all_times)) if all_times else 0.0

    if best_step == float('inf'):
        if os.path.exists(output_file):
            print(f"  [{label}] ⚠ 所有试验均未找到可行解，"
                  f"已保存最后一次 blocking 的部分轨迹: {output_file}")
        else:
            print(f"  [{label}] ⚠ 所有试验均未找到可行解，且无部分轨迹可保存")
        print(f"  [{label}] 平均运行时间: {avg_time:.4f}秒")
        return 0, 0.0, 0, avg_time

    print(f"  [{label}] [保存完成] 最终步数: {best_step} 步 ✓ "
          f"(成功{success_count}/{num_runs})")
    print(f"  [{label}] 最优运行时间: {best_time:.4f}秒")
    print(f"  [{label}] 平均运行时间: {avg_time:.4f}秒")
    return best_step, best_time, success_count, avg_time


if __name__ == '__main__':
    with open('instance.yaml', 'r') as f:
        instance = yaml.load(f, Loader=yaml.Loader)

    print("=" * 80)
    print(f"动态追加任务对比实验: 地图={_MAP_FILE}, 规模={instance['experiment_size']}")
    inject_desc = f"固定注入时刻={T_ADD}" if T_ADD is not None else f"注入比例={RATIO}"
    print(f"追加任务数={NUM_ADD}, {inject_desc}, "
          f"task_seed={TASK_SEED}, 每方法运行={RUNS}次取最优")
    print("=" * 80)

    new_tasks = generate_additional_tasks(instance, NUM_ADD, seed=TASK_SEED)
    plan = build_events(instance, new_tasks, RATIO, ga_seed=GA_SEED, fixed_t_add=T_ADD)
    if plan is None:
        print("[终止] 参照静态解不可行，无法确定注入时刻")
        raise SystemExit(1)
    print(f"t_add={plan['t_add']} "
          f"(参照: {plan['ref_method']}, makespan={plan['ref_static_makespan']})")

    # 保存追加任务信息供可视化使用（两方法共用同一组事件）
    dyn_info = {
        't_add': plan['t_add'],
        'num_initial_tasks': len(instance['tasks']),
        'additional_tasks': [
            {'pickup': e['task']['pickup'], 'dropoff': e['task']['dropoff'],
             'agent': e['agent']} for e in plan['events']
        ],
    }
    with open('yaml/dynamic_tasks.yaml', 'w') as f:
        yaml.dump(dyn_info, f, allow_unicode=True)

    orig_step, orig_time, orig_succ, orig_avg = run_dynamic(
        Planning, instance, plan['events'], GA_SEED,
        'yaml/output_ga_original_dynamic.yaml', num_runs=RUNS, label='原版')
    imp_step, imp_time, imp_succ, imp_avg = run_dynamic(
        PlanningImproved, instance, plan['events'], GA_SEED,
        'yaml/output_ga_improved_dynamic.yaml', num_runs=RUNS, label='改进版')

    result = {
        'task_seed': TASK_SEED,
        't_add': plan['t_add'],
        'ref_method': plan['ref_method'],
        'ref_static_makespan': plan['ref_static_makespan'],
        'num_runs': RUNS,
        'original_makespan': orig_step if orig_step > 0 else None,
        'improved_makespan': imp_step if imp_step > 0 else None,
        'original_success': orig_step > 0,
        'improved_success': imp_step > 0,
        'original_success_count': orig_succ,
        'improved_success_count': imp_succ,
        'original_time': orig_time,
        'improved_time': imp_time,
        'original_avg_time': orig_avg,
        'improved_avg_time': imp_avg,
    }

    print("\n" + "=" * 80)
    print(f"原版最优:   {'失败' if orig_step == 0 else str(orig_step) + ' 步'}"
          f"  (成功{orig_succ}/{RUNS})")
    print(f"改进版最优: {'失败' if imp_step == 0 else str(imp_step) + ' 步'}"
          f"  (成功{imp_succ}/{RUNS})")

    config = {'num_add': NUM_ADD, 't_add': T_ADD, 'ratio': RATIO,
              'runs': RUNS, 'task_seed': TASK_SEED, 'ga_seed': GA_SEED}
    tag = f"t{T_ADD}" if T_ADD is not None else f"r{RATIO}"
    summary_file = (f"yaml/dynamic_summary_{instance['experiment_size']}"
                    f"_add{NUM_ADD}_{tag}.yaml")
    with open(summary_file, 'w') as f:
        yaml.dump({'config': config, 'result': result}, f, allow_unicode=True)
    print(f"\n汇总已保存: {summary_file}")