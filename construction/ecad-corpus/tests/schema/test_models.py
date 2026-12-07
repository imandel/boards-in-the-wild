from __future__ import annotations

import math
import unittest
from datetime import UTC, datetime

from ecad_corpus.schema import (
    AcceptedBoardInstanceRelation,
    AttemptStatus,
    BoardInstance,
    BoardSide,
    CandidateBoardInstanceRelation,
    Homography,
    ImageCrop,
    LabelObservation,
    NormalizedBoardSide,
    ObservationOrigin,
    ObservationProvenance,
    PhotoIdentityGroup,
    Point,
    Polygon,
    RelationEvidence,
    SnapshotKind,
    SourceSnapshot,
    StageAttempt,
    SubjectType,
)

NOW = datetime(2026, 7, 10, 12, 0, tzinfo=UTC)
IDENTITY = Homography(rows=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)))


class CanonicalModelInvariantTests(unittest.TestCase):
    def test_source_snapshot_is_versioned_and_uses_logical_roots(self) -> None:
        snapshot = SourceSnapshot(
            snapshot_id="snapshot_20260710",
            source_id="source_import",
            logical_root_ids=("logical_root_a", "logical_root_b"),
            captured_at=NOW,
            snapshot_kind=SnapshotKind.CATALOG,
        )
        self.assertEqual(snapshot.schema_version, "1.0.0")
        with self.assertRaisesRegex(ValueError, "sorted"):
            SourceSnapshot(
                snapshot_id="snapshot_20260710",
                source_id="source_import",
                logical_root_ids=("logical_root_b", "logical_root_a"),
                captured_at=NOW,
                snapshot_kind=SnapshotKind.CATALOG,
            )
        with self.assertRaisesRegex(ValueError, "schema_version"):
            SourceSnapshot(
                snapshot_id="snapshot_20260710",
                source_id="source_import",
                logical_root_ids=("logical_root_a",),
                captured_at=NOW,
                snapshot_kind=SnapshotKind.CATALOG,
                schema_version="2.0.0",
            )

    def test_stage_attempt_preserves_failure_invariants(self) -> None:
        with self.assertRaisesRegex(ValueError, "reason_code"):
            StageAttempt(
                attempt_id="attempt_1",
                subject_id="subject_1",
                stage_name="normalize",
                implementation="baseline",
                implementation_version="v1",
                input_fingerprint="input_fp",
                config_fingerprint="config_fp",
                status=AttemptStatus.FAILED,
                created_at=NOW,
            )

        failure = StageAttempt(
            attempt_id="attempt_1",
            subject_id="subject_1",
            stage_name="normalize",
            implementation="baseline",
            implementation_version="v1",
            input_fingerprint="input_fp",
            config_fingerprint="config_fp",
            status=AttemptStatus.FAILED,
            reason_code="unsupported_format",
            error_type="ParseError",
            error_message="format is unsupported",
            artifact_uri="artifact://attempt_1/log",
            runtime_seconds=0.25,
            created_at=NOW,
        )
        self.assertEqual(failure.reason_code, "unsupported_format")

    def test_board_instance_rejects_nonfinite_or_unmapped_crop_geometry(self) -> None:
        with self.assertRaisesRegex(ValueError, "finite"):
            Point(math.nan, 0.0)
        polygon = Polygon(points=(Point(0.0, 0.0), Point(10.0, 0.0), Point(0.0, 10.0)))
        with self.assertRaisesRegex(ValueError, "requires crop_to_photo_transform"):
            BoardInstance(
                board_instance_id="board_instance_1",
                photo_asset_id="photo_asset_1",
                crop=ImageCrop(x=0.0, y=0.0, width=10.0, height=10.0),
            )

        instance = BoardInstance(
            board_instance_id="board_instance_1",
            photo_asset_id="photo_asset_1",
            board_polygon=polygon,
            crop=ImageCrop(x=0.0, y=0.0, width=10.0, height=10.0),
            crop_to_photo_transform=IDENTITY,
        )
        self.assertEqual(instance.board_polygon, polygon)

    def test_side_identity_group_observation_and_relations_have_typed_invariants(self) -> None:
        with self.assertRaisesRegex(TypeError, "BoardSide"):
            NormalizedBoardSide(
                normalized_board_side_id="normalized_side_1",
                normalized_board_id="normalized_board_1",
                source_cad_asset_id="cad_asset_1",
                normalization_attempt_id="attempt_1",
                side="front",  # type: ignore[arg-type]
            )

        side = NormalizedBoardSide(
            normalized_board_side_id="normalized_side_1",
            normalized_board_id="normalized_board_1",
            source_cad_asset_id="cad_asset_1",
            normalization_attempt_id="attempt_1",
            side=BoardSide.FRONT,
        )
        group = PhotoIdentityGroup(
            photo_identity_group_id="photo_group_1",
            representative_photo_asset_id="photo_asset_a",
            member_photo_asset_ids=("photo_asset_a", "photo_asset_b"),
        )
        observation = LabelObservation(
            label_observation_id="label_1",
            subject_type=SubjectType.BOARD_INSTANCE,
            subject_id="board_instance_1",
            task="matched_region_is_populated",
            value=True,
            provenance=ObservationProvenance(
                origin=ObservationOrigin.HUMAN,
                producer="reviewer_1",
            ),
            observed_at=NOW,
            confidence=1.0,
        )
        candidate = CandidateBoardInstanceRelation(
            candidate_relation_id="candidate_relation_1",
            normalized_board_side_id=side.normalized_board_side_id,
            board_instance_id="board_instance_1",
            evidence_origins=(RelationEvidence.GEOMETRIC_REGISTRATION,),
            created_at=NOW,
        )
        accepted = AcceptedBoardInstanceRelation(
            accepted_relation_id="accepted_relation_1",
            candidate_relation_id=candidate.candidate_relation_id,
            normalized_board_side_id=side.normalized_board_side_id,
            board_instance_id="board_instance_1",
            decision_observation_id=observation.label_observation_id,
            accepted_at=NOW,
        )

        self.assertEqual(side.side, BoardSide.FRONT)
        self.assertEqual(group.representative_photo_asset_id, "photo_asset_a")
        self.assertEqual(accepted.candidate_relation_id, candidate.candidate_relation_id)


if __name__ == "__main__":
    unittest.main()
