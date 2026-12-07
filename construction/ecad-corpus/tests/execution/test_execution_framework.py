from __future__ import annotations

import unittest

from ecad_corpus.execution import (
    AvailableResources,
    Checkpoint,
    GPUDevice,
    ItemStatus,
    MergeValidationError,
    PlanValidationError,
    ResourcePreflightError,
    ResourceRequirements,
    RuntimeProvenance,
    WorkItem,
    WorkPlan,
    WorkResult,
    complete_checkpoint,
    ensure_preflight,
    merge_completions,
    preflight,
    run_bounded,
    shard_for_id,
)


def make_plan(
    *,
    config: dict[str, object] | None = None,
    inputs: tuple[str, ...] = tuple(f"board:{i}" for i in range(31)),
) -> WorkPlan:
    return WorkPlan.build(
        stage_name="fixture-stage",
        implementation="fixture",
        implementation_version="1.0",
        schema_version="1",
        config=config or {"threshold": 0.8, "modes": ["front", "back"]},
        items=(WorkItem(subject, f"input-{subject}") for subject in inputs),
        shard_count=5,
    )


def completion_for(plan: WorkPlan, shard_index: int, provenance: RuntimeProvenance | None = None):
    checkpoint = Checkpoint(
        plan_fingerprint=plan.plan_fingerprint,
        shard_index=shard_index,
        results=tuple(
            WorkResult(
                canonical_id=item.canonical_id,
                status=ItemStatus.SUCCEEDED,
                output_fingerprint=f"output-{item.canonical_id}",
            )
            for item in plan.items_for_shard(shard_index)
        ),
        runtime_provenance=provenance or RuntimeProvenance(),
    )
    return complete_checkpoint(plan, checkpoint)


class TestFingerprintsAndSharding(unittest.TestCase):
    def test_plan_and_assignments_are_independent_of_input_order(self) -> None:
        ids = tuple(f"design:{index}" for index in range(50))
        forward = make_plan(inputs=ids)
        reverse = make_plan(inputs=tuple(reversed(ids)))

        self.assertEqual(forward.plan_fingerprint, reverse.plan_fingerprint)
        self.assertEqual(forward.input_fingerprint, reverse.input_fingerprint)
        self.assertEqual(forward.items, reverse.items)
        self.assertEqual(
            [forward.shard_for(identifier) for identifier in ids],
            [shard_for_id(identifier, 5) for identifier in ids],
        )
        self.assertEqual(shard_for_id("design:alpha", 7), 3)

    def test_config_and_input_changes_invalidate_plan(self) -> None:
        baseline = make_plan(config={"nested": {"a": 1, "b": [2, 3]}})
        reordered = make_plan(config={"nested": {"b": [2, 3], "a": 1}})
        changed_config = make_plan(config={"nested": {"a": 2, "b": [2, 3]}})
        changed_input = make_plan(inputs=tuple(f"board:{index}" for index in range(32)))
        changed_input_fingerprint = WorkPlan.build(
            stage_name=baseline.stage_name,
            implementation=baseline.implementation,
            implementation_version=baseline.implementation_version,
            schema_version=baseline.schema_version,
            config=baseline.config,
            items=(
                WorkItem(item.canonical_id, "changed-input")
                if item.canonical_id == baseline.items[0].canonical_id
                else item
                for item in baseline.items
            ),
            shard_count=baseline.shard_count,
        )
        tool_v1 = WorkPlan.build(
            stage_name="fixture-stage",
            implementation="fixture",
            implementation_version="1.0",
            schema_version="1",
            config={"nested": {"a": 1, "b": [2, 3]}},
            items=baseline.items,
            shard_count=5,
            tool_versions={"renderer": "1.0"},
        )
        tool_v2 = WorkPlan.build(
            stage_name="fixture-stage",
            implementation="fixture",
            implementation_version="1.0",
            schema_version="1",
            config={"nested": {"a": 1, "b": [2, 3]}},
            items=baseline.items,
            shard_count=5,
            tool_versions={"renderer": "1.1"},
        )

        self.assertEqual(baseline.config_fingerprint, reordered.config_fingerprint)
        self.assertEqual(baseline.plan_fingerprint, reordered.plan_fingerprint)
        self.assertNotEqual(baseline.config_fingerprint, changed_config.config_fingerprint)
        self.assertNotEqual(baseline.plan_fingerprint, changed_config.plan_fingerprint)
        self.assertNotEqual(baseline.input_fingerprint, changed_input.input_fingerprint)
        self.assertNotEqual(baseline.plan_fingerprint, changed_input.plan_fingerprint)
        self.assertNotEqual(baseline.input_fingerprint, changed_input_fingerprint.input_fingerprint)
        self.assertNotEqual(baseline.plan_fingerprint, changed_input_fingerprint.plan_fingerprint)
        self.assertNotEqual(tool_v1.tool_versions_fingerprint, tool_v2.tool_versions_fingerprint)
        self.assertNotEqual(tool_v1.plan_fingerprint, tool_v2.plan_fingerprint)

    def test_runtime_provenance_never_changes_canonical_result_identity(self) -> None:
        plan = make_plan()
        local = completion_for(
            plan,
            0,
            RuntimeProvenance(
                hostname="workstation", workspace="/tmp/a", gpu_descriptors=("GPU A",)
            ),
        )
        scheduled = completion_for(
            plan,
            0,
            RuntimeProvenance(
                hostname="compute-node",
                scheduler_job_id="123",
                workspace="/scratch/other",
                gpu_descriptors=("GPU B",),
            ),
        )

        self.assertEqual(local.checkpoint_fingerprint, scheduled.checkpoint_fingerprint)
        self.assertEqual(local.result_fingerprint, scheduled.result_fingerprint)
        merged_a = merge_completions(
            plan,
            [completion_for(plan, index) for index in range(plan.shard_count)],
            runtime_provenance=RuntimeProvenance(hostname="one"),
        )
        merged_b = merge_completions(
            plan,
            [
                completion_for(plan, index, RuntimeProvenance(hostname="two"))
                for index in reversed(range(plan.shard_count))
            ],
            runtime_provenance=RuntimeProvenance(hostname="two"),
        )
        self.assertEqual(merged_a.result_fingerprint, merged_b.result_fingerprint)


class TestMergeValidation(unittest.TestCase):
    def test_merge_is_stable_id_sorted_and_order_independent(self) -> None:
        plan = make_plan()
        completions = [completion_for(plan, index) for index in range(plan.shard_count)]
        merged = merge_completions(plan, reversed(completions))

        self.assertEqual(
            tuple(sorted(result.canonical_id for result in merged.results)),
            tuple(result.canonical_id for result in merged.results),
        )
        self.assertEqual(len(merged.results), len(plan.items))
        self.assertEqual(merged.status, "complete")

    def test_merge_rejects_missing_or_duplicate_completion(self) -> None:
        plan = make_plan()
        completions = [completion_for(plan, index) for index in range(plan.shard_count)]
        with self.assertRaisesRegex(MergeValidationError, "missing"):
            merge_completions(plan, completions[:-1])
        with self.assertRaisesRegex(MergeValidationError, "duplicate"):
            merge_completions(plan, completions + [completions[0]])

    def test_completion_requires_every_assigned_item_to_be_terminal(self) -> None:
        plan = make_plan()
        shard_index = next(
            index for index in range(plan.shard_count) if plan.items_for_shard(index)
        )
        item = plan.items_for_shard(shard_index)[0]
        partial = Checkpoint(
            plan_fingerprint=plan.plan_fingerprint,
            shard_index=shard_index,
            results=(WorkResult(item.canonical_id, ItemStatus.RUNNING),),
        )
        with self.assertRaisesRegex(PlanValidationError, "incomplete|non-terminal"):
            complete_checkpoint(plan, partial)


class TestResourcePreflight(unittest.TestCase):
    def test_cpu_memory_and_compatible_gpu_requirements(self) -> None:
        available = AvailableResources(
            cpu_cores=8,
            memory_mib=32_000,
            gpu_devices=(
                GPUDevice(kind="cuda", capability=(8, 0), name="device-one"),
                GPUDevice(kind="cuda", capability=(7, 5), name="device-two"),
            ),
        )
        requirements = ResourceRequirements(
            cpu_cores=4,
            memory_mib=16_000,
            gpu_count=1,
            gpu_kind="cuda",
            min_gpu_capability=(8, 0),
        )

        report = ensure_preflight(requirements, available)
        self.assertTrue(report.satisfied)
        self.assertEqual(len(report.compatible_gpus), 1)

    def test_gpu_stage_fails_clearly_without_a_gpu_fallback(self) -> None:
        requirements = ResourceRequirements(gpu_count=1, gpu_kind="cuda", min_gpu_capability=(8, 0))
        report = preflight(requirements, AvailableResources(cpu_cores=16, memory_mib=64_000))

        self.assertFalse(report.satisfied)
        self.assertIn("requires 1 compatible cuda", report.issues[0])
        with self.assertRaises(ResourcePreflightError):
            ensure_preflight(requirements, AvailableResources(cpu_cores=16, memory_mib=64_000))


class TestBoundedLocalExecution(unittest.TestCase):
    def test_failures_are_preserved_and_order_is_stable(self) -> None:
        items = (WorkItem("b", "in-b"), WorkItem("a", "in-a"))

        def worker(item: WorkItem) -> WorkResult:
            if item.canonical_id == "b":
                raise RuntimeError("fixture failure")
            return WorkResult(item.canonical_id, ItemStatus.SUCCEEDED, output_fingerprint="out-a")

        results = run_bounded(items, worker, max_workers=2)
        self.assertEqual([result.canonical_id for result in results], ["a", "b"])
        self.assertEqual(results[0].status, ItemStatus.SUCCEEDED)
        self.assertEqual(results[1].status, ItemStatus.FAILED)
        self.assertEqual(results[1].reason_code, "worker_exception")


if __name__ == "__main__":
    unittest.main()
