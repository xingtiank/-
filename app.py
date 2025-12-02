import json
import math
import heapq
import sys
# 下面两个库用于绘图，不参与核心算法
import matplotlib.pyplot as plt
import networkx as nx


class TrafficAssignmentManual:
    def __init__(self, network_data, demand_data):
        # 定义图结构
        self.nodes = {}
        self.adj = {}
        self.edges = {}
        self.demands = []

        # 初始化数据
        self._build_network(network_data)
        self._parse_demand(demand_data)

    def _build_network(self, data):
        nodes = data["nodes"]
        links = data["links"]

        # 1. 存节点
        for i, name in enumerate(nodes["name"]):
            self.nodes[name] = (nodes["x"][i], nodes["y"][i])
            self.adj[name] = []

        # 2. 存路段 (双向)
        for i in range(len(links["between"])):
            u_str, v_str = links["between"][i][0], links["between"][i][1]
            cap = links["capacity"][i]
            spd = links["speedmax"][i]

            # 计算距离
            x1, y1 = self.nodes[u_str]
            x2, y2 = self.nodes[v_str]
            dist = math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
            t0 = dist / spd

            # 定义边的属性模板
            edge_attrs = {
                'capacity': cap,
                't0': t0,
                'dist': dist,
                'flow': 0.0,
                'cost': t0
            }

            # 添加正向 u->v
            self.adj[u_str].append(v_str)
            self.edges[(u_str, v_str)] = edge_attrs.copy()

            # 添加反向 v->u
            self.adj[v_str].append(u_str)
            self.edges[(v_str, u_str)] = edge_attrs.copy()

    def _parse_demand(self, data):
        for s, t, vol in zip(data["from"], data["to"], data["amount"]):
            self.demands.append({'s': s, 't': t, 'vol': vol})

    # Dijkstra 最短路算法
    def _dijkstra(self, start_node, end_node, weight_key='cost'):
        """
        实现 Dijkstra 算法
        :param start_node: 起点
        :param end_node: 终点
        :param weight_key: 使用哪个属性作为权重
        :return: (cost, path_list)
        """
        # 距离表：初始化为无穷大
        distances = {node: float('inf') for node in self.nodes}
        previous = {node: None for node in self.nodes}
        distances[start_node] = 0

        # 优先队列
        pq = [(0, start_node)]

        while pq:
            current_dist, u = heapq.heappop(pq)
            if u == end_node:
                break

            # 删除：如果当前距离大于记录的距离，说明该节点已被处理过更优的
            if current_dist > distances[u]:
                continue

            # 遍历邻居
            if u in self.adj:
                for v in self.adj[u]:
                    # 获取边的权重
                    weight = self.edges[(u, v)][weight_key]
                    distance = current_dist + weight

                    # 松弛操作
                    if distance < distances[v]:
                        distances[v] = distance
                        previous[v] = u
                        heapq.heappush(pq, (distance, v))

        # 路径回溯
        path = []
        curr = end_node
        if distances[end_node] == float('inf'):
            return float('inf'), []  # 无通路

        while curr is not None:
            path.append(curr)
            curr = previous[curr]
        path.reverse()  # 翻转得到 起点->终点

        return distances[end_node], path

    # 阻抗更新与积分函数
    def _update_costs(self):
        for k in self.edges:
            t0 = self.edges[k]['t0']
            q = self.edges[k]['flow']
            c = self.edges[k]['capacity']
            self.edges[k]['cost'] = t0 * (1 + (q / c) ** 2)

    def _calc_integral(self, flow, t0, cap):
        # Integral of t0*(1+(x/c)^2) dx = t0 * (x + x^3 / (3*c^2))
        return t0 * (flow + (flow ** 3) / (3 * cap ** 2))

    def _calculate_tstt(self):
        tstt = 0
        for attrs in self.edges.values():
            tstt += attrs['flow'] * attrs['cost']
        return tstt

    def _reset_flows(self):
        for k in self.edges:
            self.edges[k]['flow'] = 0
            self.edges[k]['cost'] = self.edges[k]['t0']

    # 交通分配逻辑
    # 算法 1: 全有全无
    def assign_all_or_nothing(self):
        self._reset_flows()
        for d in self.demands:
            cost, path = self._dijkstra(d['s'], d['t'], weight_key='cost')
            if not path: continue

            # 加载流量
            vol = d['vol']
            for i in range(len(path) - 1):
                u, v = path[i], path[i + 1]
                self.edges[(u, v)]['flow'] += vol

        self._update_costs()
        return self._calculate_tstt()

    # 算法 2: 增量分配
    def assign_incremental(self, steps=4):
        self._reset_flows()
        fraction = 1.0 / steps
        for _ in range(steps):
            self._update_costs()
            for d in self.demands:
                _, path = self._dijkstra(d['s'], d['t'], weight_key='cost')
                if not path: continue
                vol_chunk = d['vol'] * fraction
                for i in range(len(path) - 1):
                    self.edges[(path[i], path[i + 1])]['flow'] += vol_chunk
        self._update_costs()
        return self._calculate_tstt()

    # 算法 3: Frank-Wolfe 用户均衡
    def assign_frank_wolfe(self, max_iter=100, tolerance=1e-4):
        # 1. 初始化
        self.assign_all_or_nothing()

        for iteration in range(max_iter):
            # 记录当前主流量 X
            current_flows = {k: v['flow'] for k, v in self.edges.items()}

            # 2. 寻找辅助流 Y
            aux_flows = {k: 0.0 for k in self.edges}
            for d in self.demands:
                _, path = self._dijkstra(d['s'], d['t'], weight_key='cost')
                for i in range(len(path) - 1):
                    aux_flows[(path[i], path[i + 1])] += d['vol']

            # 3. 线性搜索最佳步长 alpha
            def objective(alpha):
                val = 0
                for k, attrs in self.edges.items():
                    x = current_flows[k]
                    y = aux_flows[k]
                    new_flow = x + alpha * (y - x)
                    val += self._calc_integral(new_flow, attrs['t0'], attrs['capacity'])
                return val

            # 黄金分割法手写
            a, b = 0, 1
            gr = (math.sqrt(5) + 1) / 2
            c = b - (b - a) / gr
            d = a + (b - a) / gr
            while abs(b - a) > 1e-4:
                if objective(c) < objective(d):
                    b = d
                else:
                    a = c
                c = b - (b - a) / gr
                d = a + (b - a) / gr
            alpha = (a + b) / 2

            # 4. 更新流量
            max_change = 0
            for k in self.edges:
                old_f = current_flows[k]
                new_f = old_f + alpha * (aux_flows[k] - old_f)
                self.edges[k]['flow'] = new_f
                diff = abs(new_f - old_f)
                if diff > max_change: max_change = diff

            self._update_costs()
            if max_change < tolerance:
                print(f"  [Frank-Wolfe] 收敛于第 {iteration + 1} 次迭代。")
                break

        return self._calculate_tstt()

    # 可视化 (仅绘图时使用 NetworkX)
    def visualize(self, title):
        G_vis = nx.DiGraph()
        for name, coord in self.nodes.items():
            G_vis.add_node(name, pos=coord)

        for (u, v), attrs in self.edges.items():
            G_vis.add_edge(u, v, flow=attrs['flow'], capacity=attrs['capacity'])

        pos = nx.get_node_attributes(G_vis, 'pos')

        plt.figure(figsize=(10, 8))
        # 中文字体设置
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
        plt.rcParams['axes.unicode_minus'] = False

        nx.draw_networkx_nodes(G_vis, pos, node_size=500, node_color='lightblue')
        nx.draw_networkx_labels(G_vis, pos)

        edges_list = []
        widths = []
        edge_labels = {}
        colors = []

        for u, v, d in G_vis.edges(data=True):
            edges_list.append((u, v))
            f = d['flow']
            width = 1 + (f / 600)
            widths.append(width)

            if f > 0:
                edge_labels[(u, v)] = int(f)

            vc = f / d['capacity']
            if vc > 1.0:
                colors.append('red')
            elif vc > 0.8:
                colors.append('orange')
            elif f < 10:
                colors.append('lightgray')
            else:
                colors.append('green')

        nx.draw_networkx_edges(G_vis, pos, edgelist=edges_list, width=widths,
                               edge_color=colors, arrowstyle='-|>', arrowsize=15)
        nx.draw_networkx_edge_labels(G_vis, pos, edge_labels=edge_labels, font_color='black')

        plt.title(title)
        plt.axis('off')
        plt.show()


if __name__ == "__main__":
    import os

    if not os.path.exists("network.json"):
        print("错误：请确保 network.json 在当前目录下")
        sys.exit()

    with open("network.json", 'r') as f:
        n_data = json.load(f)
    with open("demand.json", 'r') as f:
        d_data = json.load(f)
    #  创建模型
    model = TrafficAssignmentManual(n_data, d_data)

    print("\n不考虑拥堵，最快路径")
    sample_ods = [("A", "F"), ("A", "G"), ("F", "A")]
    for s, t in sample_ods:
        cost, path = model._dijkstra(s, t, weight_key='t0')
        print(f"  {s}->{t}: 路径 {path}, 时间 {cost:.4f}h")

    print("\n考虑拥堵，最快路径")
    model.assign_frank_wolfe(max_iter=100)  # 先跑一次UE更新阻抗
    for s, t in sample_ods:
        cost, path = model._dijkstra(s, t, weight_key='cost')
        print(f"  {s}->{t}: 路径 {path}, 实际耗时 {cost:.4f}h")

    print("\n仅考虑 A->F (2000)")
    # 临时覆盖需求
    model.demands = [{'s': 'A', 't': 'F', 'vol': 2000}]
    model.assign_frank_wolfe()
    print("  检查 A->F 流量分布:")
    for (u, v), attrs in model.edges.items():
        if attrs['flow'] > 10:
            print(f"    路段 {u}->{v}: 流量 {attrs['flow']:.1f}, 耗时 {attrs['cost']:.4f}")

    print("\n全网用户均衡分配")
    # 恢复需求
    model.demands = []
    for s, t, vol in zip(d_data["from"], d_data["to"], d_data["amount"]):
        model.demands.append({'s': s, 't': t, 'vol': vol})

    tstt = model.assign_frank_wolfe()
    print(f"\n  全网总行程时间 (TSTT): {tstt:.2f} hours")

    print("\n  路段流量明细:")
    print(f"  {'Link':<10} | {'Flow':<8} | {'Cap':<8} | {'V/C':<6} | {'Cost'}")
    print("  " + "-" * 50)
    # 按节点名称排序以便查阅
    sorted_edges = sorted(model.edges.items(), key=lambda x: x[0])
    for (u, v), attrs in sorted_edges:
        if attrs['flow'] > 0:
            vc = attrs['flow'] / attrs['capacity']
            print(f"  {u}->{v:<5} | {attrs['flow']:<8.0f} | {attrs['capacity']:<8} | {vc:<6.2f} | {attrs['cost']:.3f}")

    print("\n正在生成可视化图表...")
    model.visualize("Final Traffic Flow (Manual Frank-Wolfe)")