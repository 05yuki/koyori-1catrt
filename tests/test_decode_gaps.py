import sqlite3
import unittest

from tools.decode_gaps import intervals, measure, replay_stats


class TestDecodeGaps(unittest.TestCase):
    def test_overlap_and_clipping(self):
        rows = [(0, 0, 20, "a"), (0, 5, 10, "nested"), (0, 15, 25, "b"),
                (0, 29, 40, "c"), (0, 41, 50, "outside")]
        totals, counts, longest = measure(rows, 3, 39)
        for result in (totals, longest):
            self.assertEqual(result, {("b", "c"): 4})
        self.assertEqual(counts, {("b", "c"): 1})

    def test_graph_and_memops(self):
        db = sqlite3.connect(":memory:")
        db.executescript("""
        CREATE TABLE CUPTI_ACTIVITY_KIND_GRAPH_TRACE(deviceId,start,end,graphExecId);
        INSERT INTO CUPTI_ACTIVITY_KIND_GRAPH_TRACE VALUES (1,10,15,8),(1,24,40,9);
        CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(deviceId,start,end,copyKind);
        INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (1,15,19,8);
        CREATE TABLE CUPTI_ACTIVITY_KIND_MEMSET(deviceId,start,end);
        INSERT INTO CUPTI_ACTIVITY_KIND_MEMSET VALUES (1,18,23);
        """)
        self.assertEqual(measure(intervals(db), 10, 40)[0], {("memset", "graph:9"): 1})
        db.close()

    def test_repeated_boundary(self):
        rows = [(0, 1, 2, "a"), (0, 5, 7, "a"), (0, 8, 10, "a")]
        totals, counts, longest = measure(rows, 0, 11)
        self.assertEqual(sum(totals.values()), 6)
        self.assertEqual(counts["a", "a"], 2)
        self.assertEqual(longest["a", "a"], 3)

    def test_other_device_fills_gap(self):
        rows = [(0, 0, 4, "a"), (1, 2, 7, "b"), (0, 8, 10, "c")]
        self.assertEqual(measure(rows, 0, 10)[0], {("b", "c"): 1})

    def test_replay_counts_concurrent_work_and_excludes_partial_launch(self):
        db = sqlite3.connect(":memory:")
        db.executescript("""
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(
            deviceId,globalPid,contextId,correlationId,graphNodeId,start,end);
        INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES
          (0,1,1,1,7,10,12), (0,1,1,1,8,18,20),
          (0,1,1,2,7,30,31), (0,1,1,2,8,35,40),
          (0,1,1,3,7,50,52), (0,1,1,3,8,53,60);
        """)
        rows = [(0, 4, 16, "copy"), (0, 10, 12, "a"), (0, 18, 20, "b"),
                (0, 30, 31, "a"), (0, 35, 40, "b")]
        self.assertEqual(list(replay_stats(db, 0, rows, 10, 55)), [(7, 2, 2, 10, 3)])
        db.close()
