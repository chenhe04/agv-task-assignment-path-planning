# step2_run_cbs_ta.py
"""
CBS-TA（makespan版）：联合任务分配 + 路径规划的完整对比基线（不含GA）
文献: Hönig, Kiesel, Tinka, Durham, Ayanian (2018),
      "Conflict-Based Search with Optimal Task Assignment", AAMAS 2018.

与原文的两处适配（论文中需注明）:
1. 任务为 pickup→dropoff 两段式: 代价矩阵元素
   c[i][j] = d(start_i, pickup_j) + d(pickup_j, dropoff_j) + 2*(REQUIRED_STAY-1)
   （到达帧计入停留1帧，与 planning_cbs 低层语义一致，是该车完成时间的可采纳下界）
2. 目标函数由 sum-of-costs 改为 makespan:
   分配下界 LB(π) = max_i c[i][π(i)]，按 LB 非递减顺序枚举分配（最佳优先+剪枝）

外层: TA 懒生成器（k-best 分配按 makespan 下界非递减产出）+ 全局森林 open list，
      某棵约束树的根节点被扩展时生成下一分配入森林（原文步骤6）
内层: 复用 PlanningCBS(objective='makespan') 增量接口 create_root/expand
终止: 森林最小key 与 未生成分配下界 均 >= 当前最优 makespan
      → 当前解即联合最优（Sharon et al. 2015 同构论证）

注意: 现有 PlanningCBS 接口为 ordered_tasks[i] → AGV i（前缀连续映射），
故本脚本要求 num_agv == num_tasks（本项目三规模实例均满足）。
CBS 为确定性算法，无需多次运行取最优。
"""

import os
import time
import heapq
from collections import deque

import yaml

from planning_cbs import (PlanningCBS, BASE_STOP_TIME, LOAD_UNLOAD_TIME,
                          LowLevelLimitExceeded)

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

TA_TIME_LIMIT = 300                       # 外层TA枚举总时限（秒）
TA_MAX_CT_NODES = 50000                   # 全森林累计CT扩展节点预算
REQUIRED_STAY = BASE_STOP_TIME + LOAD_UNLOAD_TIME
INF_COST = 10 ** 9
MOVES4 = [(1, 0), (-1, 0), (0, 1), (0, -1)]

OUTPUT_FILE = 'yaml/output_cbs_ta.yaml'
TEMP_FILE = 'yaml/output_cbs_ta_temp.yaml'


def load_free_cells():
    with open(MAP_FILE, 'r', encoding='utf-8') as f:
        map_data = yaml.load(f, Loader=yaml.Loader)
    free = set()
    for y in range(map_data['map']['height']):
        for x in range(map_data['map']['width']):
            if map_data['map']['data'][y][x] != 1:
                free.add((x, y))
    return free


def bfs(goal, free):
    dist = {goal: 0}
    dq = deque([goal])
    while dq:
        cx, cy = dq.popleft()
        for dx, dy in MOVES4:
            nb = (cx + dx, cy + dy)
            if nb in free and nb not in dist:
                dist[nb] = dist[(cx, cy)] + 1
                dq.append(nb)
    return dist


def build_cost_matrix(agv_starts, tasks, free):
    """c[i][j] = AGV i 独立完成任务 j 的最短完成时间（忽略他车，可采纳下界）"""
    n_agv = len(agv_starts)
    n_tasks = len(tasks)
    dist_fields = {}
    for t in tasks:
        for key in ('pickup', 'dropoff'):
            w = (int(t[key][0]), int(t[key][1]))
            if w not in dist_fields:
                dist_fields[w] = bfs(w, free)

    cost = [[INF_COST] * n_tasks for _ in range(n_agv)]
    for i in range(n_agv):
        s = (int(agv_starts[i][0]), int(agv_starts[i][1]))
        for j in range(n_tasks):
            p = (int(tasks[j]['pickup'][0]), int(tasks[j]['pickup'][1]))
            d = (int(tasks[j]['dropoff'][0]), int(tasks[j]['dropoff'][1]))
            d1 = dist_fields[p].get(s)
            d2 = dist_fields[d].get(p)
            if d1 is not None and d2 is not None:
                cost[i][j] = d1 + d2 + 2 * (REQUIRED_STAY - 1)
    return cost


def partial_lb(assigned, remaining, cost, n_tasks):
    """部分分配的可采纳下界:
    已分配任务取实际 c 值; 未分配任务取剩余AGV中的最小 c 值; 聚合用 max。
    任何完整延拓的 makespan 下界都不小于此值。"""
    lb = 0
    for j, i in enumerate(assigned):
        lb = max(lb, cost[i][j])
    for j in range(len(assigned), n_tasks):
        if not remaining:
            return INF_COST
        lb = max(lb, min(cost[i][j] for i in remaining))
    return lb

def save_solution(step, assigned):
    """copy-on-best 落盘，并附加 metadata（格式与 optimal_paths_full.yaml 一致）"""
    with open(TEMP_FILE, 'r') as f:
        data = yaml.load(f, Loader=yaml.Loader)
    meta = {
        'makespan': int(step),
        'assignment': {f'agent{i}': int(j) for j, i in enumerate(assigned)},
    }
    data = {'metadata': meta, 'schedule': data['schedule']}
    with open(OUTPUT_FILE, 'w') as f:
        yaml.dump(data, f)


class AssignmentGenerator:
    """k-best 分配懒生成器（对应原文步骤2/6的分配生成机制）。
    内部为部分分配树 + 最小堆，按 makespan 下界非递减顺序产出完整分配。
    首个产出即下界最小的分配（等价于原文 Hungarian 初始解）。
    平局裁决: 同LB时深度大的先弹出（深度优先扎向叶子），
    避免 makespan 的 max 型LB大量同值导致广度优先枚举爆炸。"""

    def __init__(self, cost, n_agv, n_tasks):
        self.cost = cost
        self.n_agv = n_agv
        self.n_tasks = n_tasks
        self.counter = 0
        self.deadline = None
        all_agents = tuple(range(n_agv))
        root_lb = partial_lb((), all_agents, cost, n_tasks)
        self.heap = [(root_lb, 0, self.counter, (), all_agents)]

    def peek_lb(self):
        """尚未产出的所有分配的下界（可采纳）"""
        return self.heap[0][0] if self.heap else INF_COST

    def next(self):
        """产出下一个完整分配 (lb, assigned)；耗尽返回 None；超时抛 TimeoutError"""
        while self.heap:
            if self.deadline is not None and time.time() > self.deadline:
                raise TimeoutError
            lb, _, _, assigned, remaining = heapq.heappop(self.heap)
            if len(assigned) == self.n_tasks:
                return lb, assigned
            j = len(assigned)
            for i in remaining:
                child_assigned = assigned + (i,)
                child_remaining = tuple(a for a in remaining if a != i)
                child_lb = partial_lb(child_assigned, child_remaining,
                                      self.cost, self.n_tasks)
                self.counter += 1
                heapq.heappush(self.heap,
                               (child_lb, -len(child_assigned), self.counter,
                                child_assigned, child_remaining))
        return None

def solve_cbs_ta(agv_starts, tasks):
    """CBS-TA 森林交错版（Hönig et al. 2018 原文结构, makespan适配）:
    - 全局 open list 同时容纳多棵约束树的 CT 节点（搜索森林）
    - 某棵树的根节点被扩展时，懒生成下一个最优分配并建树入堆（原文步骤6）
    - 最优性证书: 森林最小key 与 未生成分配下界 均 >= 当前最优 makespan
    """
    n_agv = len(agv_starts)
    n_tasks = len(tasks)
    if n_agv != n_tasks:
        raise NotImplementedError(
            f"当前 PlanningCBS 接口要求 num_agv == num_tasks，实际为 {n_agv}/{n_tasks}。"
            "如需支持空闲AGV，请先扩展 PlanningCBS 的任务映射接口。"
        )

    free = load_free_cells()
    cost = build_cost_matrix(agv_starts, tasks, free)
    print("\n[TA] 代价矩阵 c[i][j]（单车最短完成时间，含装卸停留，可采纳下界）:")
    for i, row in enumerate(cost):
        print(f"      AGV{i}: {row}")

    gen = AssignmentGenerator(cost, n_agv, n_tasks)
    global_lb = gen.peek_lb()

    start_time = time.time()
    counter = 0
    open_heap = []          # 全局森林 open list: (key0, key1, counter, tid, node, is_root)
    trees = {}              # tid -> {'planner', 'assigned', 'lb'}
    next_tree_id = 0
    expanded_total = 0
    generated = 0
    skipped = 0
    best_makespan = INF_COST
    best_assigned = None
    aborted_reason = None

    def add_assignment(lb, assigned):
        nonlocal next_tree_id, counter, skipped
        ordered_tasks = [None] * n_agv
        for j, i in enumerate(assigned):
            ordered_tasks[i] = tasks[j]
        planner = PlanningCBS(
            agv_starts=agv_starts,
            tasks=ordered_tasks,
            output_file=TEMP_FILE,
            objective='makespan',
        )
        root = planner.create_root()   # 低层超限会抛出 LowLevelLimitExceeded
        if root is None:
            skipped += 1
            print(f"[TA] 分配(LB={lb})根节点静态不可达，跳过")
            return False
        tid = next_tree_id
        next_tree_id += 1
        trees[tid] = {'planner': planner, 'assigned': assigned, 'lb': lb}
        counter += 1
        heapq.heappush(open_heap,
                       (root['key'][0], root['key'][1], counter, tid, root, True))
        mapping = {f'AGV{i}': f'任务{j}' for j, i in enumerate(assigned)}
        print(f"[TA] 第{generated}个分配入森林 (LB={lb}): {mapping}")
        return True

    def pull_next_assignment():
        """懒生成下一分配；根不可行则连续拉取，维持森林不变式"""
        nonlocal generated, aborted_reason
        while True:
            if time.time() - start_time > TA_TIME_LIMIT:
                aborted_reason = '外层超限'
                return False
            item = gen.next()
            if item is None:
                return False
            generated += 1
            if add_assignment(*item):
                return True

    # 初始分配（原文步骤2：等价于 Hungarian 初始最优分配）
    try:
        pull_next_assignment()
    except LowLevelLimitExceeded:
        aborted_reason = '低层超限'
    except TimeoutError:
        aborted_reason = '外层超限'

    while aborted_reason is None:
        open_min = open_heap[0][0] if open_heap else INF_COST
        next_lb = gen.peek_lb()

        # 最优性证书: 森林中所有节点与所有未生成分配的下界均 >= 当前最优
        if (best_assigned is not None
                and open_min >= best_makespan and next_lb >= best_makespan):
            print(f"\n[TA] 最优性证书成立: 森林最小key={open_min}, "
                  f"未生成分配下界={next_lb} ≥ makespan={best_makespan}")
            break

        if not open_heap:
            if next_lb >= best_makespan:
                break
            try:
                if not pull_next_assignment():
                    break
            except LowLevelLimitExceeded:
                aborted_reason = '低层超限'
                break
            except TimeoutError:
                aborted_reason = '外层超限'
                break
            continue

        if (time.time() - start_time > TA_TIME_LIMIT
                or expanded_total >= TA_MAX_CT_NODES):
            aborted_reason = '外层超限'
            break

        _, _, _, tid, node, is_root = heapq.heappop(open_heap)
        tree = trees[tid]
        expanded_total += 1

        try:
            status, payload = tree['planner'].expand(node)
        except LowLevelLimitExceeded:
            aborted_reason = '低层超限'
            break

        if status == 'solution':
            T = tree['planner'].write_schedule(payload)
            if T < best_makespan:
                best_makespan = T
                best_assigned = tree['assigned']
                save_solution(T, best_assigned)
                print(f"  ✓ 无冲突解 makespan={T}（已保存，待最优性证书确认）")
        else:
            for child in payload:
                counter += 1
                heapq.heappush(open_heap,
                               (child['key'][0], child['key'][1],
                                counter, tid, child, False))

        # 原文步骤6: 根节点被扩展时，生成下一个最优分配方案加入森林
        if is_root:
            try:
                pull_next_assignment()
            except LowLevelLimitExceeded:
                aborted_reason = '低层超限'
                break
            except TimeoutError:
                aborted_reason = '外层超限'
                break

    if os.path.exists(TEMP_FILE):
        os.remove(TEMP_FILE)

    if aborted_reason is not None:
        print(f"\n[TA] 中止（{aborted_reason}），结果不保证最优")

    return {
        'makespan': best_makespan if best_assigned is not None else None,
        'assignment': best_assigned,
        'root_lb': global_lb,
        'tried': generated,
        'skipped': skipped,
        'ct_nodes': expanded_total,
        'optimal_proven': best_assigned is not None and aborted_reason is None,
        'time': time.time() - start_time,
    }


if __name__ == '__main__':
    with open('instance.yaml', 'r') as f:
        instance = yaml.load(f, Loader=yaml.Loader)

    agv_starts = instance['agv_starts']
    tasks = instance['tasks']

    print("=" * 80)
    print("步骤2：CBS-TA 联合任务分配+路径规划（完整对比基线，makespan最优）")
    print("=" * 80)
    print(f"AGV起点: {agv_starts}")
    print(f"任务数: {len(tasks)}")
    print(f"AGV数: {len(agv_starts)}")
    print(f"使用地图: {MAP_FILE}")
    print("确定性算法，单次运行即为最终结果")

    result = solve_cbs_ta(agv_starts, tasks)

    print("\n" + "=" * 80)
    print("最终结果")
    print("=" * 80)
    if result['makespan'] is not None:
        print(f"  最优 makespan: {result['makespan']}")
        print(f"  理论下界（根节点LB）: {result['root_lb']}")
        print(f"  与下界差距: {result['makespan'] - result['root_lb']}")
        print(f"  最优分配: " + str({f'AGV{i}': f'任务{j}'
                                for j, i in enumerate(result['assignment'])}))
        print(f"  最优性: {'已证明（联合最优）' if result['optimal_proven'] else '未证明（存在失败/超限分支）'}")
        print(f"  实际求解的完整分配数: {result['tried']}")
        print(f"  总计算时间: {result['time']:.4f} 秒")
        print(f"  输出文件: {OUTPUT_FILE}")
    else:
        print("  失败: 未找到任何可行解")
        print(f"  尝试分配数: {result['tried']}")
        print(f"  总计算时间: {result['time']:.4f} 秒")

    print("\n" + "=" * 80)
    print("【对比实验】")
    print("=" * 80)
    print("  1. 你们的手法 GA+A*+Q: python step2_run_paper_method_GA_improved.py")
    print("  2. 完整对比基线 CBS-TA: python step2_run_cbs_ta.py")
    print("  3. 联合最优参照 完整MILP: python step3_run_mip.py (MIP_MODE=2)")
    print("  预期: small实例 CBS-TA 应与完整MILP一致（makespan=16），互为验证")