from __future__ import annotations

import networkx as nx
import pandas as pd
import plotly.graph_objects as go


def build_focus_subgraph(graph: nx.DiGraph, center_node: str, depth: int = 2) -> nx.DiGraph:
    if center_node not in graph:
        return nx.DiGraph()
    nodes = {center_node}
    frontier = {center_node}
    for _ in range(depth):
        next_frontier = set()
        for node in frontier:
            next_frontier.update(graph.predecessors(node))
            next_frontier.update(graph.successors(node))
        nodes.update(next_frontier)
        frontier = next_frontier
    return graph.subgraph(nodes).copy()


def plot_subgraph(subgraph: nx.DiGraph, node_scores: pd.DataFrame) -> go.Figure:
    figure = go.Figure()
    if subgraph.number_of_nodes() == 0:
        figure.update_layout(title="No subgraph available")
        return figure

    pos = nx.spring_layout(subgraph, seed=11)
    node_lookup = node_scores.set_index("tx_id")

    edge_x = []
    edge_y = []
    for source, target in subgraph.edges():
        x0, y0 = pos[source]
        x1, y1 = pos[target]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

    figure.add_trace(
        go.Scatter(
            x=edge_x,
            y=edge_y,
            mode="lines",
            line=dict(width=1, color="#8c8c8c"),
            hoverinfo="none",
            name="Flows",
        )
    )

    node_x = []
    node_y = []
    node_text = []
    node_color = []
    for node in subgraph.nodes():
        x, y = pos[node]
        row = node_lookup.loc[node]
        node_x.append(x)
        node_y.append(y)
        node_color.append(row["risk_score"])
        node_text.append(f"{node}<br>Risk: {row['risk_score']:.2f}<br>{row['explanation']}")

    figure.add_trace(
        go.Scatter(
            x=node_x,
            y=node_y,
            mode="markers+text",
            text=list(subgraph.nodes()),
            textposition="top center",
            marker=dict(size=18, color=node_color, colorscale="YlOrRd", showscale=True, colorbar=dict(title="Risk")),
            hovertext=node_text,
            hoverinfo="text",
            name="Transactions",
        )
    )

    figure.update_layout(
        title="Suspicious Transaction Subgraph",
        template="plotly_white",
        margin=dict(l=20, r=20, t=50, b=20),
        xaxis=dict(showgrid=False, zeroline=False, visible=False),
        yaxis=dict(showgrid=False, zeroline=False, visible=False),
    )
    return figure
