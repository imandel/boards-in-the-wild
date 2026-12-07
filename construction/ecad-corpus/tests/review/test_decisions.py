import multiprocessing
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[2] / "src"))

from ecad_corpus.review import (  # noqa: E402
    DecisionLog,
    DecisionRecord,
    DuplicateDecisionError,
    ParquetUnavailableError,
    compact_to_parquet,
    deterministic_export,
    read_jsonl,
)

STAMP_1 = "2026-07-10T12:00:00Z"
STAMP_2 = "2026-07-10T12:00:01Z"


def decision(decision_id, label, revision=1, base_revision=None, **kwargs):
    return DecisionRecord(
        decision_id=decision_id,
        reviewer_id=kwargs.pop("reviewer_id", "reviewer-a"),
        created_at=kwargs.pop("created_at", STAMP_1),
        task_id=kwargs.pop("task_id", "task"),
        subject_id=kwargs.pop("subject_id", "subject"),
        label=label,
        revision=revision,
        base_revision=revision - 1 if base_revision is None else base_revision,
        **kwargs,
    )


def _append_duplicate_from_process(path: str, start, results) -> None:
    """Race two cooperative server processes on the same immutable event ID."""

    start.wait(timeout=10)
    try:
        DecisionLog(path).append(decision("same-event", "yes"))
    except DuplicateDecisionError:
        results.put("duplicate")
    except Exception as exc:  # pragma: no cover - assertion below surfaces this detail.
        results.put(f"error:{type(exc).__name__}:{exc}")
    else:
        results.put("appended")


class DecisionContractTest(unittest.TestCase):
    def test_append_and_replay_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "decisions.jsonl"
            log = DecisionLog(path)
            first = decision("d1", "yes")
            second = decision("d2", "no", revision=2, created_at=STAMP_2, comment="changed")
            log.append(first)
            log.append(second)
            self.assertEqual(read_jsonl(path), [first, second])
            state = log.replay()
            self.assertEqual(state.current[("task", "subject")], second)
            self.assertEqual(state.unresolved_conflicts, ())
            self.assertEqual(log.export(), deterministic_export([second, first]))
            with self.assertRaises(DuplicateDecisionError):
                log.append(first)

    @unittest.skipUnless(os.name == "posix", "POSIX advisory locking is required")
    def test_two_process_duplicate_append_is_serialized(self):
        context = multiprocessing.get_context("spawn")
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "decisions.jsonl")
            start = context.Event()
            results = context.Queue()
            workers = [
                context.Process(target=_append_duplicate_from_process, args=(path, start, results))
                for _ in range(2)
            ]
            for worker in workers:
                worker.start()
            start.set()
            for worker in workers:
                worker.join(timeout=10)
                self.assertEqual(worker.exitcode, 0)
            outcomes = sorted(results.get(timeout=1) for _ in workers)
            self.assertEqual(outcomes, ["appended", "duplicate"])
            self.assertEqual(len(read_jsonl(path)), 1)

    def test_deterministic_export_orders_subject_revision_and_ties(self):
        records = [
            decision("z", "no", subject_id="b", revision=1),
            decision("a", "yes", subject_id="a", revision=2, created_at=STAMP_2),
            decision("b", "yes", subject_id="a", revision=1),
        ]
        exported = deterministic_export(records)
        lines = exported.splitlines()
        self.assertEqual(
            [line.split('"decision_id":"')[1].split('"', 1)[0] for line in lines], ["b", "a", "z"]
        )
        self.assertEqual(exported, deterministic_export(list(reversed(records))))
        self.assertTrue(exported.endswith("\n"))

    def test_concurrent_revision_is_visible_as_conflict_and_resolvable(self):
        with tempfile.TemporaryDirectory() as directory:
            log = DecisionLog(Path(directory) / "decisions.jsonl")
            left = decision("left", "yes", reviewer_id="a")
            right = decision("right", "no", reviewer_id="b", created_at=STAMP_2)
            log.append(left)
            log.append(right)
            state = log.replay()
            self.assertEqual(len(state.conflicts), 1)
            conflict = state.conflicts[0]
            self.assertEqual(conflict.decision_ids, ("left", "right"))
            self.assertEqual(conflict.labels, ("no", "yes"))
            self.assertFalse(conflict.resolved)

            resolution = decision(
                "resolution",
                "yes",
                revision=2,
                created_at="2026-07-10T12:00:02Z",
                conflict_status="resolved",
                conflict_with=("left", "right"),
                resolves_decision_ids=("left", "right"),
                supersedes_decision_id="right",
            )
            log.append(resolution)
            state = log.replay()
            self.assertTrue(state.conflicts[0].resolved)
            self.assertEqual(state.unresolved_conflicts, ())
            self.assertEqual(state.current[("task", "subject")].decision_id, "resolution")

    def test_same_label_same_revision_records_are_branches_not_a_timestamp_choice(self):
        with tempfile.TemporaryDirectory() as directory:
            log = DecisionLog(Path(directory) / "decisions.jsonl")
            log.append(decision("left", "yes", comment="geometry-a"))
            log.append(decision("right", "yes", comment="geometry-b", created_at=STAMP_2))
            state = log.replay()
            self.assertEqual(state.conflicts[0].decision_ids, ("left", "right"))
            self.assertEqual(state.conflicts[0].labels, ("yes",))
            self.assertEqual(len(state.unresolved_conflicts), 1)
            self.assertNotIn(("task", "subject"), state.current)

            log.append(
                decision(
                    "resolution",
                    "yes",
                    revision=2,
                    created_at="2026-07-10T12:00:02Z",
                    conflict_status="resolved",
                    resolves_decision_ids=("left", "right"),
                    supersedes_decision_id="right",
                )
            )
            state = log.replay()
            self.assertEqual(state.unresolved_conflicts, ())
            self.assertEqual(state.current[("task", "subject")].decision_id, "resolution")

    def test_conflict_resolution_must_be_explicit_later_and_cover_every_branch(self):
        with self.assertRaisesRegex(ValueError, "requires conflict_status=resolved"):
            decision("invalid", "yes", resolves_decision_ids=("left",))
        with self.assertRaisesRegex(ValueError, "requires resolves_decision_ids"):
            decision("invalid", "yes", conflict_status="resolved")

        with tempfile.TemporaryDirectory() as directory:
            log = DecisionLog(Path(directory) / "decisions.jsonl")
            left = decision("left", "yes")
            right = decision("right", "no", created_at=STAMP_2)
            incomplete = decision(
                "incomplete-resolution",
                "yes",
                revision=2,
                created_at="2026-07-10T12:00:02Z",
                conflict_status="resolved",
                resolves_decision_ids=("left",),
            )
            for record in (left, right, incomplete):
                log.append(record)
            self.assertEqual(len(log.replay().unresolved_conflicts), 1)

        with tempfile.TemporaryDirectory() as directory:
            log = DecisionLog(Path(directory) / "decisions.jsonl")
            premature = decision(
                "premature",
                "yes",
                conflict_status="resolved",
                resolves_decision_ids=("left", "right"),
            )
            left = decision("left", "yes", revision=2, created_at=STAMP_2)
            right = decision("right", "no", revision=2, created_at="2026-07-10T12:00:02Z")
            for record in (premature, left, right):
                log.append(record)
            with self.assertRaisesRegex(ValueError, "same-or-later revision"):
                log.replay()

    def test_jsonl_validation_rejects_bad_revision_and_timestamp(self):
        with self.assertRaises(ValueError):
            decision("bad", "yes", revision=2, base_revision=0)
        with self.assertRaises(ValueError):
            decision("bad-time", "yes", created_at="2026-07-10T12:00:00+00:00")

    def test_parquet_is_clean_optional_integration_seam(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "decisions.parquet"
            try:
                result = compact_to_parquet(
                    [decision("d2", "yes", subject_id="b"), decision("d1", "yes", subject_id="a")],
                    destination,
                )
            except ParquetUnavailableError as exc:
                self.assertIn("pyarrow", str(exc))
                self.assertFalse(destination.exists())
            else:
                self.assertEqual(result, destination)
                self.assertTrue(destination.exists())
                import pyarrow.parquet as pq

                rows = pq.read_table(destination).to_pylist()
                self.assertEqual([row["decision_id"] for row in rows], ["d1", "d2"])


if __name__ == "__main__":
    unittest.main()
