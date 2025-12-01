import json
import math
import networkx as nx
import matplotlib.pyplot as plt
import os
import sys

class TrafficAssignment:
    def __init__(self, network_data, demand_data):
        self.G = nx.DiGraph()  # 有向图
        self.demands = []
        self.pos = {}  # 节点坐标用于绘图
        self._build_network(network_data)
        self._parse_demand(demand_data)

    def _build_network(self, data):
        # 构建路网，计算长度和自由流时间
        try:
            nodes = data["nodes"]
            links = data["links"]

            # 添加节点和坐标
            for i, name in enumerate(nodes["name"]):
                self.pos[name] = (nodes["x"][i], nodes["y"][i])
                self.G.add_node(name, x=nodes["x"][i], y=nodes["y"][i])

            # 添加路段 (双向)
            num_links = len(links["between"])
            for i in range(num_links):
                u_str, v_str = links["between"][i][0], links["between"][i][1]  # 解析 "AB" -> "A", "B"
                u, v = u_str, v_str

                cap = links["capacity"][i]
                spd = links["speedmax"][i]

                # 计算距离 (欧几里得距离)
                x1, y1 = self.pos[u]
                x2, y2 = self.pos[v]
                dist = math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)  # 单位：km

                # 计算 t0 (自由流时间，单位：小时)
                t0 = dist / spd

                # 添加正向边 u->v
                self.G.add_edge(u, v, capacity=cap, t0=t0, flow=0, cost=t0, dist=dist)
                # 添加反向边 v->u (所有路段双向)
                self.G.add_edge(v, u, capacity=cap, t0=t0, flow=0, cost=t0, dist=dist)
        except KeyError as e:
            print(f"路网文件格式错误，缺少字段: {e}")
            sys.exit(1)

    def _parse_demand(self, data):
        # 解析出行需求
        try:
            for s, t, vol in zip(data["from"], data["to"], data["amount"]):
                self.demands.append({'s': s, 't': t, 'vol': vol})
        except KeyError as e:
            print(f"需求文件格式错误，缺少字段: {e}")
            sys.exit(1)

    def _link_cost_function(self, t0, flow, capacity):
        """
        公式: t = t0 * (1 + q/C)^2
        """
        return t0 * (1 + (flow / capacity) ** 2)

    def _link_integral_cost(self, t0, flow, capacity):
        """
        Frank-Wolfe目标函数的积分形式
        Integral of t0(1 + (x/c)^2) dx = t0 * (x + x^3 / (3*c^2))
        """
        return t0 * (flow + (flow ** 3) / (3 * capacity ** 2))

    def update_link_costs(self):
        # 根据当前流量更新所有路段的阻抗(时间)
        for u, v, data in self.G.edges(data=True):
            data['cost'] = self._link_cost_function(data['t0'], data['flow'], data['capacity'])

    def reset_flows(self):
        # 重置所有流量为0
        for u, v in self.G.edges():
            self.G[u][v]['flow'] = 0
            self.G[u][v]['cost'] = self.G[u][v]['t0']

    # 算法 1: 全有全无
    def assign_all_or_nothing(self, specific_demands=None):
        self.reset_flows()
        demands_to_run = specific_demands if specific_demands else self.demands

        for d in demands_to_run:
            try:
                # Dijkstra 寻找基于当前 cost 的最短路
                path = nx.shortest_path(self.G, source=d['s'], target=d['t'], weight='cost')

                # 将流量累加到路径上的每一段
                for i in range(len(path) - 1):
                    u, v = path[i], path[i + 1]
                    self.G[u][v]['flow'] += d['vol']
            except nx.NetworkXNoPath:
                print(f"No path between {d['s']} and {d['t']}")

        self.update_link_costs()
        return self.calculate_tstt()

    # 算法 2: 增量分配
    def assign_incremental(self, steps=4):
        self.reset_flows()
        fraction = 1.0 / steps

        for step in range(steps):
            self.update_link_costs()
            for d in self.demands:
                path = nx.shortest_path(self.G, source=d['s'], target=d['t'], weight='cost')
                vol_chunk = d['vol'] * fraction
                for i in range(len(path) - 1):
                    u, v = path[i], path[i + 1]
                    self.G[u][v]['flow'] += vol_chunk

        self.update_link_costs()
        return self.calculate_tstt()

    # 算法 3: 用户均衡
    def assign_frank_wolfe(self, max_iter=50, tolerance=1e-4):
        self.assign_all_or_nothing()  # 初始解

        for iteration in range(max_iter):
            current_flows = {(u, v): data['flow'] for u, v, data in self.G.edges(data=True)}

            # 寻找辅助流 y
            auxiliary_flows = {(u, v): 0 for u, v in self.G.edges()}
            for d in self.demands:
                path = nx.shortest_path(self.G, source=d['s'], target=d['t'], weight='cost')
                for i in range(len(path) - 1):
                    u, v = path[i], path[i + 1]
                    auxiliary_flows[(u, v)] += d['vol']

            # 线性搜索寻找最佳步长 alpha
            def object_func(alpha):
                val = 0
                for u, v, data in self.G.edges(data=True):
                    x = current_flows[(u, v)]
                    y = auxiliary_flows[(u, v)]
                    new_flow = x + alpha * (y - x)
                    val += self._link_integral_cost(data['t0'], new_flow, data['capacity'])
                return val

            alpha = self._golden_section_search(object_func, 0, 1)

            # 更新流量
            max_change = 0
            for u, v in self.G.edges():
                x = current_flows[(u, v)]
                y = auxiliary_flows[(u, v)]
                new_flow = x + alpha * (y - x)

                change = abs(new_flow - x)
                if change > max_change:
                    max_change = change
                self.G[u][v]['flow'] = new_flow

            self.update_link_costs()

            if max_change < tolerance:
                print(f"Frank-Wolfe 算法在第 {iteration + 1} 次迭代收敛。")
                break

        return self.calculate_tstt()

    def _golden_section_search(self, f, a, b, tol=1e-5):
        gr = (math.sqrt(5) + 1) / 2
        c = b - (b - a) / gr
        d = a + (b - a) / gr
        while abs(b - a) > tol:
            if f(c) < f(d):
                b = d
            else:
                a = c
            c = b - (b - a) / gr
            d = a + (b - a) / gr
        return (b + a) / 2

    def calculate_tstt(self):
        tstt = 0
        for u, v, data in self.G.edges(data=True):
            tstt += data['flow'] * data['cost']
        return tstt

    def print_results(self, title):
        print(f"\n--- {title} ---")
        print(f"{'路段':<10} | {'流量':<10} | {'容量':<10} | {'时间(h)':<10} | {'饱和度(V/C)':<10}")
        print("-" * 70)
        sorted_edges = sorted(self.G.edges(data=True), key=lambda x: (x[0], x[1]))
        for u, v, data in sorted_edges:
            if data['flow'] > 0:
                vc_ratio = data['flow'] / data['capacity']
                print(
                    f"{u}->{v:<5} | {data['flow']:<10.1f} | {data['capacity']:<10} | {data['cost']:<10.4f} | {vc_ratio:<10.2f}")
        print(f"网络总出行时间: {self.calculate_tstt():.2f} hours")

    def visualize(self, title="Network Flow"):
        # 支持中文显示
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'Microsoft YaHei', 'sans-serif']
        plt.rcParams['axes.unicode_minus'] = False

        plt.figure(figsize=(10, 8))
        nx.draw_networkx_nodes(self.G, self.pos, node_size=500, node_color='lightblue')
        nx.draw_networkx_labels(self.G, self.pos)

        edges = []
        widths = []
        edge_labels = {}

        for u, v, data in self.G.edges(data=True):
            edges.append((u, v))
            width = 1 + (data['flow'] / 1000)
            widths.append(width)
            if data['flow'] > 0:
                edge_labels[(u, v)] = int(data['flow'])

        nx.draw_networkx_edges(self.G, self.pos, edgelist=edges, width=widths,
                               arrowstyle='-|>', arrowsize=20, edge_color='gray')
        nx.draw_networkx_edge_labels(self.G, self.pos, edge_labels=edge_labels, font_color='red')

        plt.title(title)
        plt.axis('off')
        plt.show()


if __name__ == "__main__":
    network_file = "network.json"
    demand_file = "demand.json"

    if not os.path.exists(network_file) or not os.path.exists(demand_file):
        print("错误: 找不到 json 文件。")
        sys.exit(1)

    with open(network_file, 'r', encoding='utf-8') as f:
        net_data = json.load(f)
    with open(demand_file, 'r', encoding='utf-8') as f:
        dem_data = json.load(f)

    # 初始化模型
    model = TrafficAssignment(net_data, dem_data)
    # 问题 1: 不考虑拥堵，任意两点间的最快的路径是什么？
    print("\n>>> 问题 1: 不考虑拥堵的最快路径")
    print("说明: 使用自由流时间作为权重计算最短路。")

    # 既然是“任意两点”，这里展示 A->F 和 A->G
    sample_ods = [("A", "F"), ("A", "G"), ("F", "A")]

    for s, t in sample_ods:
        try:
            path = nx.shortest_path(model.G, source=s, target=t, weight='t0')
            time = nx.shortest_path_length(model.G, source=s, target=t, weight='t0')
            path_str = " -> ".join(path)
            print(f"  {s} 到 {t}: 路径 [{path_str}], 行程时间: {time:.4f} 小时")
        except nx.NetworkXNoPath:
            print(f"  {s} 到 {t}: 无通路")

    # 问题 2: 考虑拥堵效应，任意两点之间的最快路径是什么？
    print("\n>>> 问题 2: 考虑拥堵效应的最快路径")
    print("说明: 基于所有需求分配后的最终流量，计算阻抗，再寻径。")

    # 先运行一次用户均衡分配，得到拥堵状态
    model.assign_frank_wolfe(max_iter=100)

    for s, t in sample_ods:
        try:
            # 注意：这里使用 'cost' (拥堵时间) 而不是 't0'
            path = nx.shortest_path(model.G, source=s, target=t, weight='cost')
            time = nx.shortest_path_length(model.G, source=s, target=t, weight='cost')
            path_str = " -> ".join(path)
            print(f"  {s} 到 {t}: 路径 [{path_str}], 实际行程时间: {time:.4f} 小时")
        except:
            print(f"  {s} 到 {t}: 无通路")

    # 问题 3: 只考虑 A->F的情况
    print("\n>>> 问题 3: 单独分析 A->F")

    # 1. 备份原始需求，并临时修改需求只保留 A->F
    original_demands = model.demands
    model.demands = [{'s': 'A', 't': 'F', 'vol': 2000}]

    # 2. 运行分配
    model.assign_frank_wolfe(max_iter=100)

    # 3. 分析结果
    print("  正在检查 A->F 的流量分布...")

    # 找出所有承载了流量的路段
    used_links = []
    for u, v, data in model.G.edges(data=True):
        if data['flow'] > 0.1:  # 忽略浮点数误差
            used_links.append((u, v, data['flow'], data['cost']))

    # 打印流量详情
    print(f"  {'路段':<10} {'流量':<10} {'路段行程时间':<15}")
    print("  " + "-" * 40)
    for u, v, f, c in used_links:
        print(f"  {u}->{v:<5} {f:<10.1f} {c:<15.4f}")

    # 寻找使用的路径
    # A只有一条出路 A->B，所以必定经过 B。看 B 之后怎么走。
    print("\n  路径分析:")
    flow_AB = model.G['A']['B']['flow']
    print(f"  - 路径总流量: {flow_AB}")

    # 检查 B 的流出
    out_B = []
    if model.G.has_edge('B', 'C'): out_B.append(('C', model.G['B']['C']['flow']))
    if model.G.has_edge('B', 'D'): out_B.append(('D', model.G['B']['D']['flow']))
    if model.G.has_edge('B', 'E'): out_B.append(('E', model.G['B']['E']['flow']))

    print(f"  - 在节点 B 的分流情况: {out_B}")

    # 判断行程时间是否相等
    # 只有当存在多条路径且流量都大于0时，时间才应该相等
    try:
        time_path_1 = nx.shortest_path_length(model.G, 'A', 'F', weight='cost')
        print(f"  - 均衡状态下 A->F 的行程时间: {time_path_1:.4f} 小时")
        print("  - 结论: 如果只有一条路径被使用，时间唯一。如果多条被使用，它们的时间应相等。")
    except:
        pass

    # 恢复原始需求
    model.demands = original_demands

    # 问题 4: 考虑所有需求，全网统计
    print("\n>>> 问题 4: 考虑所有起迄点对")

    # 重新运行完整分配
    model.assign_frank_wolfe(max_iter=100)

    # 打印每个路段的流量
    model.print_results("最终路段流量表")

    # 计算总行程时间
    tstt = model.calculate_tstt()
    print(f"\n  所有出行者的总行程时间: {tstt:.2f} 小时")

    # 绘制最终图
    model.visualize("Final Results: All Demands (Frank-Wolfe)")