"""Measure gaps between traced GPU operations in an Nsight Systems SQLite export.

Capture only steady decode, using --cuda-graph-trace=node for graph replays.
Intervals are unioned across streams. Busy kernels may still stall on memory.
"""
import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
from statistics import median
from itertools import groupby
from pathlib import Path
import sqlite3


def intervals(db):
    tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    queries = []
    for kind in ("KERNEL", "MEMCPY", "MEMSET", "GRAPH_TRACE"):
        table = "CUPTI_ACTIVITY_KIND_" + kind
        if table not in tables:
            continue
        name = {
            "KERNEL": "s.value",
            "MEMCPY": "'copy:' || copyKind",
            "MEMSET": "'memset'",
            "GRAPH_TRACE": "'graph:' || graphExecId",
        }[kind]
        join = " JOIN StringIds s ON s.id = shortName" if kind == "KERNEL" else ""
        queries.append(f"SELECT deviceId, start, end, {name} FROM {table}{join}")
    if not tables.intersection({"CUPTI_ACTIVITY_KIND_KERNEL", "CUPTI_ACTIVITY_KIND_GRAPH_TRACE"}):
        raise ValueError("Missing CUDA kernel trace. Enable node tracing for CUDA Graphs.")
    return db.execute(" UNION ALL ".join(queries) + " ORDER BY 1,2,3")


def measure(rows, start, end):
    totals, counts, longest = Counter(), Counter(), Counter()
    cursor, previous = start, "<start>"
    for _, left, right, name in rows:
        if right <= cursor or left >= end:
            continue
        if left > cursor:
            pair = (previous, name)
            totals[pair] += left - cursor
            counts[pair] += 1
            longest[pair] = max(longest[pair], left - cursor)
        cursor, previous = min(end, right), name
    if cursor < end:
        pair = (previous, "<end>")
        totals[pair] += end - cursor
        counts[pair] += 1
        longest[pair] = max(longest[pair], end - cursor)
    return totals, counts, longest


def replay_stats(db, device, rows, start, end):
    """Group complete kernel spans by captured graph, excluding partial replays.

    Use the minimum kernel node ID and count as the replay signature.
    Account for activity on *all* streams, including unrelated copies.
    """
    launches = db.execute("""
        SELECT min(graphNodeId), count(*), min(start), max(end)
        FROM CUPTI_ACTIVITY_KIND_KERNEL
        WHERE deviceId=? AND graphNodeId != 0
        GROUP BY globalPid, contextId, correlationId
        HAVING min(start) >= ? AND max(end) <= ?
        ORDER BY min(start)
    """, (device, start, end))
    # Prefix maxima preserve operations which began before the graph.
    ends = []
    for _, _, right, _ in rows:
        ends.append(max(ends[-1], right) if ends else right)
    starts = [r[1] for r in rows]
    groups = defaultdict(list)
    for node, count, lo, hi in launches:
        first = bisect_left(ends, lo)
        last = bisect_left(starts, hi)
        gaps = measure(rows[first:last], lo, hi)[0]
        groups[node, count].append((hi - lo, sum(gaps.values())))
    for (node, count), samples in sorted(groups.items()):
        spans, gaps = zip(*samples)
        yield node, count, len(samples), median(spans), median(gaps)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--start-ns", type=int)
    parser.add_argument("--end-ns", type=int)
    parser.add_argument("--graph-window", action="store_true",
                        help="Bound each device by its first and last graph activity")
    parser.add_argument("--replays", action="store_true",
                        help="Show median kernel span and gaps per graph signature (node traces only)")
    parser.add_argument("--top", type=int, default=10)
    args = parser.parse_args()
    db = sqlite3.connect(args.trace.resolve().as_uri() + "?mode=ro", uri=True)
    window = {}
    if args.graph_window:
        has_graph = db.execute("SELECT 1 FROM sqlite_master WHERE name='CUPTI_ACTIVITY_KIND_GRAPH_TRACE'").fetchone()
        source = "GRAPH_TRACE" if has_graph else "KERNEL WHERE graphNodeId != 0"
        for gpu, lo, hi in db.execute(
            f"SELECT deviceId,min(start),max(end) FROM CUPTI_ACTIVITY_KIND_{source} GROUP BY deviceId"
        ):
            window[gpu] = (lo, hi)
        if not window:
            parser.error("No CUDA graph activity")
    if args.replays and not db.execute(
        "SELECT 1 FROM sqlite_master WHERE name='CUPTI_ACTIVITY_KIND_KERNEL'"
    ).fetchone():
        parser.error("--replays requires CUDA kernel node tracing")
    spans = []
    for device, group in groupby(intervals(db), key=lambda r: r[0]):
        rows = list(group)
        start = rows[0][1] if args.start_ns is None else args.start_ns
        end = max(r[2] for r in rows) if args.end_ns is None else args.end_ns
        if args.graph_window:
            if device not in window:
                continue
            start, end = max(start, window[device][0]), min(end, window[device][1])
        if end <= start:
            parser.error("Empty trace interval")
        spans.append((start, end, rows))
        totals, counts, longest = measure(rows, start, end)
        idle = sum(totals.values())
        print(f"GPU {device} span_ms={(end-start)/1e6:.3f} gap_ms={idle/1e6:.3f} gap_pct={100*idle/(end-start):.3f}")
        for pair, ns in totals.most_common(args.top):
            print(f"{ns/1e6:.3f} ms  n={counts[pair]} max_us={longest[pair]/1e3:.3f}  {pair[0]} -> {pair[1]}")

        if args.replays:
            groups = list(replay_stats(db, device, rows, start, end))
            if not groups:
                print("  No complete node replays in window")
            for node, count, n, duration, gap in groups:
                print(f"  node={node} kernels={count} replays={n} "
                      f"median_span_us={duration/1e3:.3f} median_gap_us={gap/1e3:.3f}")

    if len(spans) > 1:
        lo = max(start for start, _, _ in spans)
        hi = min(end for _, end, _ in spans)
        if hi > lo:
            merged = sorted((r for _, _, rows in spans for r in rows), key=lambda r: r[1])
            simultaneous = sum(measure(merged, lo, hi)[0].values())
            print(f"All devices idle in trace: {simultaneous / 1e6:.3f} ms "
                  f"({100 * simultaneous / (hi - lo):.3f}% of shared window)")


if __name__ == "__main__":
    main()
