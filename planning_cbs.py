# planning_cbs.py
"""
CBS (Conflict-Based Search) 路径规划器
Sharon et al. (2015), "Conflict-based search for optimal multi-agent pathfinding", AI Journal.

作为 A*+Q（原版/改进版）的对比基线：
- 高层：约束树（Constraint Tree），检测顶点/边冲突并二分分裂
- 低层：时空 A*，遵守约束、按途经点顺序行驶并强制停留装卸
- 确定性算法：同一输入必得同一解（sum-of-costs 最优）

接口与 PlanningImproved 对齐：
    PlanningCBS(agv_starts, tasks, output_file).main() -> (makespan, elapsed, False)
    不可行/超限时返回 (0, elapsed, False)
坐标约定：全程 [x, y]，障碍物判定 grid[y][x] == 1（与 planning_improved.py 一致）
"""

import os
import time
import heapq
from collections import deque

import yaml

CUSTOM_MAP_PRIORITY = [
    'custom_map.yaml',
    'map_small_traditional_aisle.yaml',
    'map_medium_traditional_aisle.yaml',
    'map_large_traditional_aisle.yaml'
]

_MAP_FILE = None
for _map_file in CUSTOM_MAP_PRIORITY:
    if os.path.exists(_map_file):
        _MAP_FILE = _map_file
        break
if _MAP_FILE is None:
    raise FileNotFoundError(
        "未找到地图文件！请先运行 step1_create_instance.py 生成地图。"
    )

# 与 planning_improved.py 保持一致的物理常量
BASE_STOP_TIME = 1
LOAD_UNLOAD_TIME = 1
MAX_PLANNING_STEPS = 300

# CBS 求解限制（超限视为不可行，与 A*+Q 的超时语义对齐）
CBS_TIME_LIMIT = 300          # 高层总时限（秒）
CBS_MAX_CT_NODES = 20000      # 约束树最大扩展节点数
LOWLEVEL_MAX_EXPANSIONS = 300000  # 单次低层 A* 最大扩展数

MOVES = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]  # 等待 + 四方向

class LowLevelLimitExceeded(Exception):
    """低层搜索超限：区别于'真无解'，须中止整个CBS而非剪枝"""
    pass

class PlanningCBS:

    def __init__(self, agv_starts=None, tasks=None,
                 output_file='yaml/output_ga_cbs.yaml',
                 max_steps=None, time_limit=CBS_TIME_LIMIT,
                 max_ct_nodes=CBS_MAX_CT_NODES, objective='soc'):
        self.output_file = output_file
        self.max_steps = max_steps if max_steps is not None else MAX_PLANNING_STEPS
        self.time_limit = time_limit
        self.max_ct_nodes = max_ct_nodes
        self.objective = objective  # 'soc' 或 'makespan'
        self.required_stay = BASE_STOP_TIME + LOAD_UNLOAD_TIME

        with open(_MAP_FILE, 'r', encoding='utf-8') as f:
            map_data = yaml.load(f, Loader=yaml.Loader)

        self.col = map_data['map']['width']
        self.row = map_data['map']['height']
        self.agent_size = len(agv_starts)

        self.free = set()
        for y in range(self.row):
            for x in range(self.col):
                if map_data['map']['data'][y][x] != 1:
                    self.free.add((x, y))

        # 途经点序列：[起点, pickup, dropoff]，任务i分给AGV i（与PlanningImproved一致）
        self.waypoints = {}
        for agent in range(self.agent_size):
            start = (int(agv_starts[agent][0]), int(agv_starts[agent][1]))
            wps = [start]
            if agent < len(tasks):
                t = tasks[agent]
                wps.append((int(t['pickup'][0]), int(t['pickup'][1])))
                wps.append((int(t['dropoff'][0]), int(t['dropoff'][1])))
            self.waypoints[agent] = wps

        # 预计算各途经点的BFS距离场（静态地图，忽略其他AGV，可采纳启发）
        self._dist_cache = {}
        for wps in self.waypoints.values():
            for w in wps[1:]:
                if w not in self._dist_cache:
                    self._dist_cache[w] = self._bfs(w)

    def _bfs(self, goal):
        dist = {goal: 0}
        dq = deque([goal])
        while dq:
            cx, cy = dq.popleft()
            for dx, dy in MOVES[1:]:
                nb = (cx + dx, cy + dy)
                if nb in self.free and nb not in dist:
                    dist[nb] = dist[(cx, cy)] + 1
                    dq.append(nb)
        return dist

    # ------------------------------------------------------------------
    # 低层：带时空约束的单AGV A*
    # 状态 = (t, x, y, k, d)
    #   k: 当前目标途经点下标(1..K-1)  d: 已在该途经点连续停留的帧数
    # ------------------------------------------------------------------
    def _lowlevel(self, agent, constraints):
        wps = self.waypoints[agent]
        K = len(wps)
        vertex = constraints['vertex']   # {(x, y, t)}
        edge = constraints['edge']       # {(ux, uy, vx, vy, t)} 禁止t-1→t时刻u→v

        # 无任务AGV：永久停在起点
        if K == 1:
            sx, sy = wps[0]
            if any((cx, cy) == (sx, sy) for cx, cy, _ in vertex):
                return None
            return [(sx, sy)]

        goal = wps[-1]
        # 停靠尾部约束：完成后永久占据goal，故goal上最晚的禁止时刻之后才能完成
        goal_block_time = max(
            (t for cx, cy, t in vertex if (cx, cy) == goal), default=-1)

        # 后缀代价：剩余途经点间距离 + 各点强制停留(到达帧计入停留，故为stay-1)
        suffix = [0] * K
        for k in range(K - 2, 0, -1):
            dm = self._dist_cache[wps[k + 1]]
            d = dm.get(wps[k])
            if d is None:
                return None
            suffix[k] = suffix[k + 1] + d + self.required_stay - 1

        def heuristic(x, y, k, d):
            dm = self._dist_cache[wps[k]]
            base = dm.get((x, y))
            if base is None:
                return None
            h = base + suffix[k]
            if (x, y) == wps[k]:
                h += max(0, self.required_stay - d)
            return h

        sx, sy = wps[0]
        h0 = heuristic(sx, sy, 1, 0)
        if h0 is None:
            return None

        start_state = (0, sx, sy, 1, 0)
        open_heap = [(h0, start_state)]
        parent = {start_state: None}
        visited = set()
        expansions = 0

        while open_heap:
            _, state = heapq.heappop(open_heap)
            if state in visited:
                continue
            visited.add(state)
            expansions += 1
            if expansions > LOWLEVEL_MAX_EXPANSIONS:
                raise LowLevelLimitExceeded()

            t, x, y, k, d = state

            # 目标：最终途经点停留满足且停靠尾部无约束冲突
            if (k == K - 1 and (x, y) == goal
                    and d >= self.required_stay and t > goal_block_time):
                path = []
                s = state
                while s is not None:
                    path.append((s[1], s[2]))
                    s = parent[s]
                path.reverse()
                return path

            if t >= self.max_steps:
                continue

            successors = []
            if (x, y) == wps[k] and d < self.required_stay:
                # 强制停留：装卸期间只能等待
                if (x, y, t + 1) not in vertex:
                    successors.append((x, y, k, d + 1))
            else:
                # 当前途经点停留完成 → 推进到下一个途经点
                if (x, y) == wps[k] and d >= self.required_stay and k < K - 1:
                    k2 = k + 1
                else:
                    k2 = k
                for dx, dy in MOVES:
                    nx, ny = x + dx, y + dy
                    if (nx, ny) not in self.free:
                        continue
                    if (nx, ny, t + 1) in vertex:
                        continue
                    if (dx or dy) and (x, y, nx, ny, t + 1) in edge:
                        continue
                    if (nx, ny) == wps[k2]:
                        d2 = d + 1 if (nx == x and ny == y and k2 == k) else 1
                    else:
                        d2 = 0
                    successors.append((nx, ny, k2, d2))

            for nx, ny, k2, d2 in successors:
                ns = (t + 1, nx, ny, k2, d2)
                if ns in parent:
                    continue
                h = heuristic(nx, ny, k2, d2)
                if h is None:
                    continue
                parent[ns] = state
                heapq.heappush(open_heap, (t + 1 + h, ns))

        return None

    # ------------------------------------------------------------------
    # 高层：约束树搜索
    # ------------------------------------------------------------------
    @staticmethod
    def _pos_at(path, t):
        return path[min(t, len(path) - 1)]

    def _find_conflict(self, paths):
        T = max(len(p) - 1 for p in paths)
        for t in range(T + 1):
            positions = [self._pos_at(p, t) for p in paths]
            # 顶点冲突（含停靠尾部）
            for i in range(self.agent_size):
                for j in range(i + 1, self.agent_size):
                    if positions[i] == positions[j]:
                        return ('vertex', i, j, positions[i], t)
            # 边冲突（对向交换）
            if t < T:
                nxt = [self._pos_at(p, t + 1) for p in paths]
                for i in range(self.agent_size):
                    for j in range(i + 1, self.agent_size):
                        if (positions[i] != nxt[i]
                                and positions[i] == nxt[j]
                                and positions[j] == nxt[i]):
                            return ('edge', i, j,
                                    (positions[i], nxt[i]), t + 1)
        return None

    def main(self):
        start_time = time.time()

        def new_constraints():
            return [{'vertex': set(), 'edge': set()}
                    for _ in range(self.agent_size)]

        root_cons = new_constraints()
        root_paths = []
        for a in range(self.agent_size):
            try:
                p = self._lowlevel(a, root_cons[a])
            except LowLevelLimitExceeded:
                print(f"[CBS] AGV{a} 低层搜索超限，中止求解")
                return 0, time.time() - start_time, False
            if p is None:
                print(f"[CBS] AGV{a} 低层无解（静态不可达或起点被约束）")
                return 0, time.time() - start_time, False
            root_paths.append(p)

        counter = 0
        root_cost = sum(len(p) - 1 for p in root_paths)
        root_makespan = max(len(p) - 1 for p in root_paths)
        if self.objective == 'makespan':
            root_key = (root_makespan, root_cost)
        else:
            root_key = (root_cost, root_makespan)
        open_heap = [(root_key[0], root_key[1], counter,
                      {'constraints': root_cons, 'paths': root_paths})]
        expanded = 0

        while open_heap:
            if (time.time() - start_time > self.time_limit
                    or expanded >= self.max_ct_nodes):
                print(f"[CBS] 超限退出: CT节点={expanded}, "
                      f"耗时={time.time() - start_time:.1f}s")
                return 0, time.time() - start_time, False

            cost, makespan, _, node = heapq.heappop(open_heap)
            expanded += 1
            paths = node['paths']
            conflict = self._find_conflict(paths)

            if conflict is None:
                elapsed = time.time() - start_time
                T = max(len(p) - 1 for p in paths)

                # 输出：所有AGV填充到统一时长（停靠尾部），格式与PlanningImproved一致
                output_data = {'schedule': {}}
                for a in range(self.agent_size):
                    schedule = []
                    for t in range(T + 1):
                        x, y = self._pos_at(paths[a], t)
                        schedule.append({'t': t, 'x': int(x), 'y': int(y)})
                    output_data['schedule'][f'agent{a}'] = schedule
                with open(self.output_file, 'w') as f:
                    yaml.dump(output_data, f)

                soc = sum(len(p) - 1 for p in paths)
                print(f"[CBS] 求解成功: makespan={T}, sum-of-costs={soc}, "
                      f"CT节点={expanded}, 耗时={elapsed:.2f}s")
                return T, elapsed, False

            ctype, ai, aj, info, t = conflict
            for agent in (ai, aj):
                child_cons = [{'vertex': set(c['vertex']),
                               'edge': set(c['edge'])}
                              for c in node['constraints']]
                if ctype == 'vertex':
                    x, y = info
                    child_cons[agent]['vertex'].add((x, y, t))
                else:
                    u, v = info  # ai: u→v, aj: v→u（t-1→t）
                    if agent == ai:
                        child_cons[agent]['edge'].add(
                            (u[0], u[1], v[0], v[1], t))
                    else:
                        child_cons[agent]['edge'].add(
                            (v[0], v[1], u[0], u[1], t))

                try:
                    new_path = self._lowlevel(agent, child_cons[agent])
                except LowLevelLimitExceeded:
                    print(f"[CBS] AGV{agent} 低层搜索超限，中止求解"
                          f"（CT节点={expanded}）")
                    return 0, time.time() - start_time, False
                if new_path is None:
                    continue

                child_paths = list(paths)
                child_paths[agent] = new_path
                child_cost = sum(len(p) - 1 for p in child_paths)
                child_makespan = max(len(p) - 1 for p in child_paths)
                counter += 1
                if self.objective == 'makespan':
                    child_key = (child_makespan, child_cost)
                else:
                    child_key = (child_cost, child_makespan)
                heapq.heappush(open_heap, (
                    child_key[0], child_key[1], counter,
                    {'constraints': child_cons, 'paths': child_paths}))

        print("[CBS] 约束树搜索完毕，无可行解")
        return 0, time.time() - start_time, False


if __name__ == '__main__':
    with open('instance.yaml', 'r') as f:
        instance = yaml.load(f, Loader=yaml.Loader)

    planning = PlanningCBS(
        agv_starts=instance['agv_starts'],
        tasks=instance['tasks'],
        output_file='yaml/output_test_cbs.yaml',
    )
    step, elapsed_time, _ = planning.main()
    print(f"完成步数: {step}")
    print(f"计算时间: {elapsed_time:.4f} 秒")