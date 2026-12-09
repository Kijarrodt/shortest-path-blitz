"""Shortest Path Blitz: fastest exact solver.

Reads the single case file from /input/<id>.in and writes one answer per
query to /output/<id>.out.  For every query (s, t) the answer is the least
total weight of a directed path from s to t, or -1 when t is unreachable.

Method: one Dijkstra run per distinct query source (heapq, exact integers),
grouping all queries that share a source, and stopping each run as soon as
every target asked from that source is settled.  Distances live in one
array that is reset only over the nodes the run actually touched, so a
run costs O(reach), never O(N) per source.
"""

import os

INF = 1 << 62


def validate_bounds(n: int, m: int, q: int) -> None:
    """Reject inputs outside the brief's bounds instead of solving garbage."""
    if not 1 <= n <= 25000:
        raise ValueError(f"nodes out of bounds: {n}")
    if not 0 <= m <= 60000:
        raise ValueError(f"edges out of bounds: {m}")
    if not 1 <= q <= 50000:
        raise ValueError(f"queries out of bounds: {q}")


def dijkstra_from_source(s, targets, adj, dist, touched):
    """Run Dijkstra from s until every target in ``targets`` is settled.

    ``targets`` maps target node -> list of query indexes asking for it;
    answers are written in place into the ``answers`` list it closes over
    through the returned ``settled`` dict of target -> distance.
    """
    from heapq import heappop, heappush

    remaining = len(targets)
    settled = {}
    dist[s] = 0
    touched.append(s)
    heap = [(0, s)]
    while heap and remaining:
        d, u = heappop(heap)
        if d != dist[u]:
            continue
        if u in targets:
            settled[u] = d
            remaining -= 1
            if not remaining:
                break
        for v, w in adj[u]:
            nd = d + w
            if nd < dist[v]:
                if dist[v] == INF:
                    touched.append(v)
                dist[v] = nd
                heappush(heap, (nd, v))
    return settled


def solve() -> None:
    in_dir = "/input"
    out_dir = "/output"
    names = [n for n in os.listdir(in_dir) if n.endswith(".in")]
    in_name = names[0]
    case_id = in_name[:-3]
    with open(os.path.join(in_dir, in_name), "rb") as f:
        data = f.read()

    nums = list(map(int, data.split()))
    n = nums[0]
    m = nums[1]
    q = nums[2]
    validate_bounds(n, m, q)

    adj = [[] for _ in range(n)]
    idx = 3
    for _ in range(m):
        u = nums[idx]
        v = nums[idx + 1]
        w = nums[idx + 2]
        idx += 3
        adj[u].append((v, w))

    # Group queries by source so each source is searched once.
    by_source = {}
    for qi in range(q):
        s = nums[idx]
        t = nums[idx + 1]
        idx += 2
        group = by_source.get(s)
        if group is None:
            by_source[s] = [(qi, t)]
        else:
            group.append((qi, t))

    answers = [-1] * q
    dist = [INF] * n
    touched = []

    for s, qlist in by_source.items():
        # Targets still unanswered for this source, target -> query indexes.
        targets = {}
        for qi, t in qlist:
            if t == s:
                answers[qi] = 0
            else:
                lst = targets.get(t)
                if lst is None:
                    targets[t] = [qi]
                else:
                    lst.append(qi)
        if not targets:
            continue

        settled = dijkstra_from_source(s, targets, adj, dist, touched)
        for t, d in settled.items():
            for qi in targets[t]:
                answers[qi] = d

        for node in touched:
            dist[node] = INF
        del touched[:]

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, case_id + ".out")
    with open(out_path, "w") as f:
        f.write("\n".join(map(str, answers)))
        f.write("\n")
    os.chmod(out_path, 0o644)


if __name__ == "__main__":
    solve()
