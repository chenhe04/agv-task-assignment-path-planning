# step1_create_instance_benchmark.py
"""
MAPF标准benchmark实例导入模块（Stern et al., 2019, movingai.com/benchmarks/mapf/）
将官方 .map + .scen 转换为本项目的 custom_map.yaml / instance.yaml，
供 GA+A*+Q 与 GA+CBS 在完全相同的实例上对比。

任务构造约定（一车一任务）:
  AGV i 起点   = 场景条目 i 的 start
  任务 i pickup = 场景条目 i 的 goal
  任务 i dropoff = 场景条目 i+N 的 goal
所有坐标均来自官方场景文件，[x, y] 约定（x=列, y=行），与项目内部表示一致。

代表性地图:
  empty-32-32            对照组（开阔）
  random-32-32-20        随机障碍20%（CBS经典压力场）
  maze-32-32-4           1格宽迷宫（CBS worst case）
  room-32-32-4           房间窄门（瓶颈冲突）
  warehouse-10-20-10-2-1 Kiva仓库161x63（领域相关，时域长，需调大max_steps）
"""

import os
import ssl
import zipfile
import urllib.request
from collections import deque

import random
import yaml

# ========== 实验配置 ==========
BENCHMARK_MAP = 'random-32-32-20'  # 见上方代表性地图列表
NUM_AGVS = 15                     # 车数=任务数（一车一任务约定）
SCEN_VARIANT = 'random'           # 'random' 或 'even'（官方场景文件类型）
SCEN_INDEX = 1                    # 场景编号1~25（对应文件名 -random-1.scen 等）
ENTRY_SELECTION = 'random'        # 'random'=场景内种子抽样（推荐）; 'first'=文献递增协议（偏短路径）
ENTRY_SEED = 6                    # 条目抽样种子（与主实验TASK_SEED语义对齐）
DATA_DIR = 'benchmark_data'       # 下载缓存目录（全部地图共享）
AUTO_DOWNLOAD = True
# ==============================

MAP_ZIP_URL = 'https://movingai.com/benchmarks/mapf/mapf-map.zip'
SCEN_ZIP_URLS = {
    'random': 'https://movingai.com/benchmarks/mapf/mapf-scen-random.zip',
    'even': 'https://movingai.com/benchmarks/mapf/mapf-scen-even.zip',
}

MOVES = [(1, 0), (-1, 0), (0, 1), (0, -1)]
def _locate(filename):
    """在DATA_DIR内递归查找文件（兼容平铺/zip原生嵌套目录），找不到返回None"""
    direct = os.path.join(DATA_DIR, filename)
    if os.path.exists(direct):
        return direct
    for root, _, files in os.walk(DATA_DIR):
        if filename in files:
            return os.path.join(root, filename)
    return None


def _download_and_extract(url, dest_dir):
    zip_name = os.path.basename(url)
    zip_path = os.path.join(dest_dir, zip_name)
    print(f"下载benchmark: {url}")
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    with urllib.request.urlopen(req, timeout=120, context=ctx) as resp:
        with open(zip_path, 'wb') as f:
            f.write(resp.read())
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(dest_dir)
    print(f"✓ 已解压 {zip_name}")


def ensure_benchmark_files(map_name):
    """确保本地有 .map 与单场景 .scen；缺失时下载官方合集zip，失败则给手动指引"""
    os.makedirs(DATA_DIR, exist_ok=True)
    map_file = f'{map_name}.map'
    scen_file = f'{map_name}-{SCEN_VARIANT}-{SCEN_INDEX}.scen'

    if AUTO_DOWNLOAD:
        try:
            if _locate(map_file) is None:
                _download_and_extract(MAP_ZIP_URL, DATA_DIR)
            if _locate(scen_file) is None:
                _download_and_extract(SCEN_ZIP_URLS[SCEN_VARIANT], DATA_DIR)
        except Exception as e:
            print(f"⚠ 自动下载失败: {e}")

    if _locate(map_file) is None or _locate(scen_file) is None:
        raise FileNotFoundError(
            f"缺少benchmark文件。请用浏览器手动下载以下zip并解压到 {DATA_DIR}/\n"
            f"  1. {MAP_ZIP_URL}\n"
            f"  2. {SCEN_ZIP_URLS[SCEN_VARIANT]}\n"
            f"解压后应能在 {DATA_DIR}/ 内找到: {map_file} 和 {scen_file}"
        )


def load_map(map_name):
    """解析 .map 文件 → grid[y][x]（0可通行, 1障碍）"""
    path = _locate(f'{map_name}.map')
    width = height = None
    rows = []
    in_map = False
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.rstrip('\n')
            if not in_map:
                parts = line.split()
                if not parts:
                    continue
                if parts[0] == 'height':
                    height = int(parts[1])
                elif parts[0] == 'width':
                    width = int(parts[1])
                elif parts[0] == 'map':
                    in_map = True
            else:
                rows.append(line)

    if width is None or height is None or len(rows) < height:
        raise ValueError(f".map文件格式异常: {path}")

    grid = []
    for y in range(height):
        row = rows[y]
        grid.append([0 if (x < len(row) and row[x] in '.G') else 1
                     for x in range(width)])
    return width, height, grid


def load_scen(map_name):
    """解析单场景文件 {map}-{variant}-{index}.scen → 条目列表
    格式: version行 + 每行 'bucket map w h sx sy gx gy optimal_length'"""
    scen_path = _locate(f'{map_name}-{SCEN_VARIANT}-{SCEN_INDEX}.scen')
    entries = []
    with open(scen_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.split()
            if not parts or parts[0] == 'version':
                continue
            if len(parts) >= 9:
                sx, sy = int(parts[4]), int(parts[5])
                gx, gy = int(parts[6]), int(parts[7])
                entries.append((sx, sy, gx, gy, float(parts[8]), len(entries)))

    if not entries:
        raise ValueError(f".scen文件格式异常（无有效条目）: {scen_path}")
    print(f"场景文件: {os.path.basename(scen_path)}（{len(entries)}条）")
    return entries

def main_component(grid, width, height):
    """最大连通域（随机障碍图可能有孤立口袋，benchmark保证域内可达）"""
    seen = [[False] * width for _ in range(height)]
    best = set()
    for sy in range(height):
        for sx in range(width):
            if grid[sy][sx] == 1 or seen[sy][sx]:
                continue
            comp = set()
            q = deque([(sx, sy)])
            seen[sy][sx] = True
            while q:
                x, y = q.popleft()
                comp.add((x, y))
                for dx, dy in MOVES:
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < width and 0 <= ny < height \
                            and grid[ny][nx] == 0 and not seen[ny][nx]:
                        seen[ny][nx] = True
                        q.append((nx, ny))
            if len(comp) > len(best):
                best = comp
    return best

def build_tasks(entries, num_agvs, component):
    """抽2N条构造N个任务；全部3N个点互不重合，失败换种子重试"""
    valid = [e for e in entries
             if (e[0], e[1]) in component and (e[2], e[3]) in component]
    need = 2 * num_agvs
    if len(valid) < need:
        raise ValueError(f"可达条目不足: 需要{need}条，仅{len(valid)}条")

    if ENTRY_SELECTION == 'first':
        attempts = [0]
    else:
        attempts = range(30)

    for attempt in attempts:
        if ENTRY_SELECTION == 'first':
            chosen = valid[:need]
        else:
            rng = random.Random(ENTRY_SEED + attempt)
            chosen = rng.sample(valid, need)

        starts = [[e[0], e[1]] for e in chosen[:num_agvs]]
        pickups = [[e[2], e[3]] for e in chosen[:num_agvs]]
        dropoffs = [[e[2], e[3]] for e in chosen[num_agvs:]]
        points = [tuple(p) for p in starts + pickups + dropoffs]
        if len(set(points)) == len(points):
            tasks = [{'pickup': pickups[i], 'dropoff': dropoffs[i]}
                     for i in range(num_agvs)]
            indices = [e[5] for e in chosen]
            if attempt > 0:
                print(f"⚠ 点重合，已用种子{ENTRY_SEED + attempt}重抽")
            return starts, tasks, indices
    raise ValueError("多次抽样仍存在点重合，请更换ENTRY_SEED或减少NUM_AGVS")

def print_grid(grid, width, height, agv_starts, tasks):
    if width > 40:
        print(f"\n（地图{width}x{height}过大，跳过字符预览）")
        return
    print("\n网格预览:")
    print("-" * (width * 2 + 4))
    for y in range(height):
        row = ""
        for x in range(width):
            if [x, y] in agv_starts:
                row += "S "
            elif [x, y] in [t['pickup'] for t in tasks]:
                row += "P "
            elif [x, y] in [t['dropoff'] for t in tasks]:
                row += "D "
            elif grid[y][x] == 1:
                row += "# "
            else:
                row += ". "
        print(row)
    print("-" * (width * 2 + 4))
    print("图例: S=AGV起点, P=取货点, D=送货点, #=障碍物, .=可通行")


def create_benchmark_instance():
    print("=" * 60)
    print(f"导入MAPF benchmark实例 - {BENCHMARK_MAP}")
    print("=" * 60)

    map_dir = ensure_benchmark_files(BENCHMARK_MAP)
    width, height, grid = load_map(BENCHMARK_MAP)
    entries = load_scen(BENCHMARK_MAP)
    component = main_component(grid, width, height)
    print(f"地图: {width}x{height}, 最大连通域{len(component)}格")

    agv_starts, tasks, indices = build_tasks(entries, NUM_AGVS, component)

    print(f"\nAGV数量: {NUM_AGVS}, 任务数量: {NUM_AGVS}")
    for i in range(NUM_AGVS):
        print(f"  AGV{i}: 起点{agv_starts[i]}  取货{tasks[i]['pickup']} -> 送货{tasks[i]['dropoff']}")

    obstacles = [[x, y] for y in range(height) for x in range(width) if grid[y][x] == 1]
    print(f"\n✓ 验证通过（所有点位于最大连通域且互不重合）")

    map_data = {
        'map': {'width': width, 'height': height, 'data': grid},
        'agvs': [{'position': s} for s in agv_starts],
        'tasks': {'initial': tasks}
    }
    with open('custom_map.yaml', 'w', encoding='utf-8') as f:
        yaml.dump(map_data, f, allow_unicode=True, default_flow_style=False)

    visual_map_file = f'map_benchmark_{BENCHMARK_MAP}_{NUM_AGVS}agv.yaml'
    with open(visual_map_file, 'w', encoding='utf-8') as f:
        yaml.dump(map_data, f, allow_unicode=True, default_flow_style=False)

    instance = {
        'name': f'benchmark_{BENCHMARK_MAP}_{NUM_AGVS}agv_seed{ENTRY_SEED}',
        'experiment_size': 'benchmark',
        'obstacle_density': 'benchmark',
        'layout_type': 'mapf_benchmark',
        'grid_size': width,
        'num_agv': NUM_AGVS,
        'num_tasks': NUM_AGVS,
        'agv_starts': agv_starts,
        'tasks': tasks,
        'obstacles': obstacles,
        'grid': grid,
        'benchmark_params': {
            'map': BENCHMARK_MAP,
            'scen_variant': SCEN_VARIANT,
            'scen_index': SCEN_INDEX,
            'entry_selection': ENTRY_SELECTION,
            'entry_seed': ENTRY_SEED,
            'entry_indices': indices
        }
    }
    with open('instance.yaml', 'w', encoding='utf-8') as f:
        yaml.dump(instance, f, allow_unicode=True, default_flow_style=False)

    print(f"\n✓ 地图已保存到 custom_map.yaml")
    print(f"✓ 可视化地图已保存到 {visual_map_file}")
    print(f"✓ 实例配置已保存到 instance.yaml")
    print_grid(grid, width, height, agv_starts, tasks)

    if width > 40 or height > 40:
        print("\n⚠ 大尺寸地图: 路径时域可能超过MAX_PLANNING_STEPS=300，"
              "请同步调大两个规划器的max_steps以保持公平")


if __name__ == "__main__":
    create_benchmark_instance()