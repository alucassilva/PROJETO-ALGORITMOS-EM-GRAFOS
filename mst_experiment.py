import sys
import subprocess

def ensure_package(pkg):
    try:
        __import__(pkg)
    except ImportError:
        print(f"🔧 Instalando dependência ausente: {pkg} ...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", pkg])

for pkg in ["pandas", "matplotlib"]:
    ensure_package(pkg)

import math
import random
import time
import tracemalloc
import os
import heapq
import pandas as pd
import matplotlib.pyplot as plt

random.seed(42)

def euclidean(a, b):
    return math.hypot(a[0]-b[0], a[1]-b[1])

class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))
        self.rank = [0]*n
    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x
    def union(self, x, y):
        rx, ry = self.find(x), self.find(y)
        if rx == ry: return False
        if self.rank[rx] < self.rank[ry]:
            self.parent[rx] = ry
        elif self.rank[rx] > self.rank[ry]:
            self.parent[ry] = rx
        else:
            self.parent[ry] = rx
            self.rank[rx] += 1
        return True

def kruskal(n, edges):
    uf = UnionFind(n)
    mst_weight = 0.0
    mst_edges = []
    edges_sorted = sorted(edges, key=lambda x: x[2])
    for u, v, w in edges_sorted:
        if uf.union(u, v):
            mst_weight += w
            mst_edges.append((u, v, w))
            if len(mst_edges) == n-1:
                break
    return mst_weight, mst_edges

def prim(n, adj):
    visited = [False]*n
    mst_weight = 0.0
    mst_edges = []
    pq = [(0, 0, -1)]
    count = 0
    while pq and count < n:
        cost, u, parent = heapq.heappop(pq)
        if visited[u]:
            continue
        visited[u] = True
        count += 1
        if parent != -1:
            mst_edges.append((parent, u, cost))
            mst_weight += cost
        for v, w in adj[u]:
            if not visited[v]:
                heapq.heappush(pq, (w, v, u))
    return mst_weight, mst_edges

def generate_complete_graph(n):
    points = [(random.random(), random.random()) for _ in range(n)]
    edges = []
    adj = [[] for _ in range(n)]
    for i in range(n):
        for j in range(i+1, n):
            w = euclidean(points[i], points[j])
            edges.append((i, j, w))
            adj[i].append((j, w))
            adj[j].append((i, w))
    return edges, adj

def generate_near_planar_graph(n, k=6):
    points = [(random.random(), random.random()) for _ in range(n)]
    adj = [[] for _ in range(n)]
    edges_set = set()
    for i in range(n):
        dists = []
        for j in range(n):
            if i==j: continue
            dists.append((euclidean(points[i], points[j]), j))
        dists.sort()
        for _, j in dists[:k]:
            w = euclidean(points[i], points[j])
            a,b = min(i,j), max(i,j)
            if (a,b) not in edges_set:
                edges_set.add((a,b))
                adj[i].append((j,w))
                adj[j].append((i,w))
    edges = [(u,v,euclidean(points[u], points[v])) for (u,v) in edges_set]
    return edges, adj

def run_experiment(sizes=[100,200,400], trials=3, outdir="mst_experiment_results"):
    os.makedirs(outdir, exist_ok=True)
    results = []
    for graph_type in ["complete", "near_planar"]:
        for n in sizes:
            for t in range(trials):
                if graph_type == "complete":
                    edges, adj = generate_complete_graph(n)
                else:
                    edges, adj = generate_near_planar_graph(n, k=6)
                tracemalloc.start()
                t0 = time.perf_counter()
                mw_k, mst_edges_k = kruskal(n, edges)
                t1 = time.perf_counter()
                current, peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                time_k = t1 - t0
                mem_k = peak / 1024.0
                tracemalloc.start()
                t0 = time.perf_counter()
                mw_p, mst_edges_p = prim(n, adj)
                t1 = time.perf_counter()
                current, peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                time_p = t1 - t0
                mem_p = peak / 1024.0
                results.append({
                    "graph_type": graph_type,
                    "n": n,
                    "trial": t+1,
                    "time_kruskal_s": time_k,
                    "mem_kruskal_kb": mem_k,
                    "mst_weight_kruskal": mw_k,
                    "time_prim_s": time_p,
                    "mem_prim_kb": mem_p,
                    "mst_weight_prim": mw_p,
                    "num_edges": len(edges)
                })
                print(f"done: {graph_type} n={n} trial={t+1} edges={len(edges)} kruskal={time_k:.4f}s prim={time_p:.4f}s")
    df = pd.DataFrame(results)
    agg = df.groupby(["graph_type","n"]).agg(
        time_kruskal_s_mean = ("time_kruskal_s","mean"),
        time_prim_s_mean = ("time_prim_s","mean"),
        mem_kruskal_kb_mean = ("mem_kruskal_kb","mean"),
        mem_prim_kb_mean = ("mem_prim_kb","mean"),
        mst_weight_kruskal_mean = ("mst_weight_kruskal","mean"),
        mst_weight_prim_mean = ("mst_weight_prim","mean")
    ).reset_index()
    df.to_csv(os.path.join(outdir,"results_detailed.csv"), index=False)
    agg.to_csv(os.path.join(outdir,"results_aggregated.csv"), index=False)
    plt.figure(figsize=(8,5))
    for graph_type in ["complete","near_planar"]:
        sub = agg[agg["graph_type"]==graph_type]
        plt.plot(sub["n"], sub["time_kruskal_s_mean"], marker='o', label=f"Kruskal ({graph_type})")
        plt.plot(sub["n"], sub["time_prim_s_mean"], marker='s', linestyle='--', label=f"Prim ({graph_type})")
    plt.xlabel("Número de vértices (n)")
    plt.ylabel("Tempo médio (s)")
    plt.title("Kruskal vs Prim — Tempo médio por tamanho de grafo")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(outdir,"tempo_comparativo.png"))
    print("\n✅ Experimento concluído!")
    print(f"Resultados salvos em: {outdir}")

if __name__ == "__main__":
    run_experiment()
