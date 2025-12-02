import streamlit as st
import json
import networkx as nx
import math
import matplotlib.pyplot as plt
import os

st.set_page_config(page_title="交通规划原理 - 算法演示", layout="wide")

# 设置 matplotlib 中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'SimSun', 'Arial Unicode MS', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False


class TrafficAssignment:
    def __init__(self, network_data, demand_data):
        self.G = nx.DiGraph()
        self.demands = []
        self.pos = {}
        self._build_network(network_data)
        self._parse_demand(demand_data)

    def _build_network(self, data):
        nodes = data["nodes"]
        links = data["links"]
        for i, name in enumerate(nodes["name"]):
            self.pos[name] = (nodes["x"][i], nodes["y"][i])
            self.G.add_node(name, pos=(nodes["x"][i], nodes["y"][i]))

        for i in range(len(links["between"])):
            u, v = links["between"][i][0], links["between"][i][1]
            cap = links["capacity"][i]
            spd = links["speedmax"][i]
            dist = math.sqrt((self.pos[v][0] - self.pos[u][0]) ** 2 + (self.pos[v][1] - self.pos[u][1]) ** 2)
            t0 = dist / spd

            self.G.add_edge(u, v, capacity=cap, t0=t0, flow=0, cost=t0, dist=dist)
            self.G.add_edge(v, u, capacity=cap, t0=t0, flow=0, cost=t0, dist=dist)

    def _parse_demand(self, data):
        for s, t, vol in zip(data["from"], data["to"], data["amount"]):
            self.demands.append({'s': s, 't': t, 'vol': vol})

    def update_link_costs(self):
        for u, v, d in self.G.edges(data=True):
            d['cost'] = d['t0'] * (1 + (d['flow'] / d['capacity']) ** 2)

    def reset_flows(self):
        for u, v in self.G.edges():
            self.G[u][v]['flow'] = 0
            self.G[u][v]['cost'] = self.G[u][v]['t0']

    def get_tstt(self):
        return sum([d['flow'] * d['cost'] for u, v, d in self.G.edges(data=True)])

    # 算法 1: 全有全无
    def solve_aon(self):
        self.reset_flows()
        for d in self.demands:
            # 始终基于 t0 寻找路径
            path = nx.shortest_path(self.G, d['s'], d['t'], weight='t0')
            for i in range(len(path) - 1):
                self.G[path[i]][path[i + 1]]['flow'] += d['vol']
        self.update_link_costs()
        return self.get_tstt()

    #算法 2: 增量分配
    def solve_incremental(self, steps=4):
        self.reset_flows()
        fraction = 1.0 / steps

        for step in range(steps):
            self.update_link_costs()  # 每一步基于上次流量更新阻抗
            for d in self.demands:
                # 基于当前阻抗找路
                path = nx.shortest_path(self.G, d['s'], d['t'], weight='cost')
                vol_chunk = d['vol'] * fraction
                for i in range(len(path) - 1):
                    self.G[path[i]][path[i + 1]]['flow'] += vol_chunk

        self.update_link_costs()
        return self.get_tstt()

    #算法 3: Frank-Wolfe 用户均衡
    def solve_ue(self, max_iter=50):
        # 初始化：基于自由流的 AON
        self.reset_flows()
        for d in self.demands:
            path = nx.shortest_path(self.G, d['s'], d['t'], weight='cost')
            for i in range(len(path) - 1):
                self.G[path[i]][path[i + 1]]['flow'] += d['vol']
        self.update_link_costs()

        # 迭代
        for _ in range(max_iter):
            curr_flows = {(u, v): d['flow'] for u, v, d in self.G.edges(data=True)}

            # 辅助流 Y (基于当前cost的AON)
            aux_flows = {(u, v): 0 for u, v in self.G.edges()}
            for d in self.demands:
                path = nx.shortest_path(self.G, d['s'], d['t'], weight='cost')
                for i in range(len(path) - 1):
                    aux_flows[(path[i], path[i + 1])] += d['vol']

            # 黄金分割法搜索最佳步长
            def obj(alpha):
                val = 0
                for u, v, d in self.G.edges(data=True):
                    x, y = curr_flows[(u, v)], aux_flows[(u, v)]
                    nf = x + alpha * (y - x)
                    # 积分项: t0 * (x + x^3/(3C^2))
                    val += d['t0'] * (nf + nf ** 3 / (3 * d['capacity'] ** 2))
                return val

            a, b = 0, 1
            for _ in range(10):  # 简单的固定次数搜索，够用了
                r1 = a + 0.382 * (b - a)
                r2 = a + 0.618 * (b - a)
                if obj(r1) < obj(r2):
                    b = r2
                else:
                    a = r1
            alpha = (a + b) / 2

            # 更新流量
            change = 0
            for u, v in self.G.edges():
                old_f = curr_flows[(u, v)]
                new_f = old_f + alpha * (aux_flows[(u, v)] - old_f)
                self.G[u][v]['flow'] = new_f
                if abs(new_f - old_f) > change: change = abs(new_f - old_f)

            self.update_link_costs()
            if change < 1e-3: break

        return self.get_tstt()


if not os.path.exists('network.json'):
    st.error("缺失文件: network.json")
    st.stop()

with open('network.json', 'r', encoding='utf-8') as f: n_data = json.load(f)
with open('demand.json', 'r', encoding='utf-8') as f: d_data = json.load(f)

model = TrafficAssignment(n_data, d_data)

st.sidebar.title("🎮 功能菜单")

# 侧边栏模式选择
mode = st.sidebar.radio(
    "请选择模式:",
    ("A. 算法核心功能展示", "B. 报告测试场景")
)

result_tstt = 0.0

#算法对比
if mode.startswith("A"):
    st.title("🧩 三种交通分配算法实现展示")


    algo = st.sidebar.selectbox("选择要运行的算法:",
                                ("1. 全有全无法",
                                 "2. 增量分配法",
                                 "3. Frank-Wolfe 用户均衡"))

    if "1." in algo:
        st.subheader("1. 全有全无法")
        st.info("原理：不考虑拥堵，所有车辆都走自由流时间最短的路。")
        result_tstt = model.solve_aon()

    elif "2." in algo:
        st.subheader("2. 增量分配法")
        st.info("原理：将需求分为 4 份，每分配一份就更新一次路阻，逐步逼近拥堵效应。")
        result_tstt = model.solve_incremental(steps=4)

    elif "3." in algo:
        st.subheader("3. Frank-Wolfe 用户均衡")
        st.success("原理：通过凸组合迭代和一维搜索，寻找严格满足 Wardrop 第一原理的均衡解（加分项）。")
        result_tstt = model.solve_ue()

else:
    st.title("📝 报告测试场景问答")

    q = st.sidebar.selectbox("选择测试问题:",
                             ("Q1. 不考虑拥堵的最短路",
                              "Q2. 考虑拥堵的最短路",
                              "Q3. 单一OD (A->F 2000)",
                              "Q4. 全网分配总时间"))

    if "Q1" in q:
        st.header("问题 1: 不考虑拥堵")
        model.solve_aon()  # 只要重置状态即可
        ods = [('A', 'F'), ('A', 'G'), ('F', 'A')]
        for s, t in ods:
            path = nx.shortest_path(model.G, s, t, weight='t0')
            time = nx.shortest_path_length(model.G, s, t, weight='t0')
            st.write(f"👉 **{s}->{t}**: `{path}` (时间: {time:.4f}h)")

    elif "Q2" in q:
        st.header("问题 2: 考虑拥堵后")
        model.solve_ue()
        ods = [('A', 'F'), ('A', 'G'), ('F', 'A')]
        for s, t in ods:
            path = nx.shortest_path(model.G, s, t, weight='cost')
            time = nx.shortest_path_length(model.G, s, t, weight='cost')
            st.write(f"👉 **{s}->{t}**: `{path}` (时间: {time:.4f}h)")

    elif "Q3" in q:
        st.header("问题 3: 仅 A->F (2000)")
        model.demands = [{'s': 'A', 't': 'F', 'vol': 2000}]
        model.solve_ue()
        st.write("已运行 Frank-Wolfe 分配。A->B 流量:", model.G['A']['B']['flow'])

    elif "Q4" in q:
        st.header("问题 4: 全网结果")
        result_tstt = model.solve_ue()
        st.metric("网络总行程时间 (TSTT)", f"{result_tstt:.2f} h")

# 结果显示与可视化
st.divider()

col1, col2 = st.columns([1, 2])

with col1:
    if mode.startswith("A") or (mode.startswith("B") and "Q4" in q):
        st.markdown("#### 📊 分配统计")
        st.metric("当前算法/场景 TSTT", f"{result_tstt:.2f} h")

        # 显示拥堵排行
        hot_links = sorted([(u, v, d) for u, v, d in model.G.edges(data=True)],
                           key=lambda x: -x[2]['flow'])[:5]
        st.caption("最拥堵路段 Top 5:")
        table_data = [{"路段": f"{u}->{v}", "流量": f"{d['flow']:.0f}", "V/C": f"{d['flow'] / d['capacity']:.2f}"}
                      for u, v, d in hot_links if d['flow'] > 0]
        st.table(table_data)

with col2:
    st.markdown("#### 🗺️ 流量可视化")

    fig, ax = plt.subplots(figsize=(8, 6))
    pos = model.pos
    edges, colors, widths = [], [], []
    edge_labels = {}

    for u, v, d in model.G.edges(data=True):
        edges.append((u, v))
        f = d['flow']
        cap = d['capacity']
        vc = f / cap if cap > 0 else 0

        # 视觉样式
        w = 1.0 + (f / 600)
        widths.append(w)

        if f < 10:
            c = '#bdc3c7'  # 灰 (无流)
        elif vc > 1.0:
            c = '#c0392b'  # 红 (拥堵)
        elif vc > 0.8:
            c = '#f39c12'  # 橙 (密集)
        else:
            c = '#27ae60'  # 绿 (畅通)
        colors.append(c)

        if f > 10: edge_labels[(u, v)] = int(f)

    nx.draw_networkx_edges(model.G, pos, ax=ax, edgelist=edges, width=widths, edge_color=colors, arrowsize=15,
                           arrowstyle='-|>')
    nx.draw_networkx_nodes(model.G, pos, ax=ax, node_size=400, node_color='#2980b9')
    nx.draw_networkx_labels(model.G, pos, ax=ax, font_color='white', font_size=9, font_weight='bold')
    nx.draw_networkx_edge_labels(model.G, pos, edge_labels=edge_labels, ax=ax, font_size=7)

    # 简单的图例
    from matplotlib.lines import Line2D

    legend_elements = [
        Line2D([0], [0], color='#c0392b', lw=3, label='严重拥堵 (V/C > 1)'),
        Line2D([0], [0], color='#f39c12', lw=2, label='中度拥堵 (V/C > 0.8)'),
        Line2D([0], [0], color='#27ae60', lw=2, label='畅通'),
    ]
    ax.legend(handles=legend_elements, loc='lower right', fontsize='small')
    plt.axis('off')
    st.pyplot(fig)