import json
import os
from dataclasses import replace
from pathlib import Path

import pytest

from lob_forge.holdout import (
    assert_no_holdout_leakage,
    assert_terminal_holdout_partition,
    build_holdout_manifest,
    canonical_json_sha256,
    holdout_manifest_source_root,
    read_development_rows,
    read_holdout_manifest,
    read_holdout_rows,
    reserve_final_holdout_evaluation,
    verify_final_holdout_result,
    verify_holdout_manifest,
    verify_holdout_manifest_file,
    write_development_csv,
    write_final_holdout_result,
    write_holdout_manifest,
)

FIXTURE_GIT_COMMIT = "a" * 40


def test_final_holdout_reservation_blocks_overlapping_data_across_candidates_and_manifests(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.csv"
    source.write_text("date,partition,label\nd1,first,1\nd2,second,-1\nd3,second,0\n")
    manifest = build_holdout_manifest(
        source,
        split_column="date",
        holdout_values=["d2"],
        created_at_utc="2026-09-07T00:00:00Z",
        git_commit=FIXTURE_GIT_COMMIT,
        candidate_sha256="a" * 64,
    )
    reserve_final_holdout_evaluation(manifest=manifest, candidate_sha256="a" * 64, explicit_final_evaluation=True)
    for altered in (
        replace(manifest, notes="different notes", candidate_sha256="b" * 64),
        replace(manifest, split_column="partition", holdout_values=("second",), candidate_sha256="b" * 64),
    ):
        with pytest.raises(FileExistsError, match="already reserved/evaluated"):
            reserve_final_holdout_evaluation(manifest=altered, candidate_sha256="b" * 64, explicit_final_evaluation=True)
    disjoint = replace(manifest, holdout_values=("d3",), candidate_sha256="c" * 64)
    token = reserve_final_holdout_evaluation(manifest=disjoint, candidate_sha256="c" * 64, explicit_final_evaluation=True)
    assert token["reservation_id"]


def test_copying_the_same_data_within_a_study_does_not_reset_exposure(tmp_path: Path) -> None:
    sources = [tmp_path / name / "source.csv" for name in ("original", "copy")]
    for source in sources:
        source.parent.mkdir()
        source.write_text("date,label\nheldout,1\n")
    first = build_holdout_manifest(
        sources[0],
        split_column="date",
        holdout_values=["heldout"],
        created_at_utc="2026-09-07T00:00:00Z",
        git_commit=FIXTURE_GIT_COMMIT,
        candidate_sha256="a" * 64,
        source_root=tmp_path,
    )
    reserve_final_holdout_evaluation(
        manifest=first,
        candidate_sha256="a" * 64,
        explicit_final_evaluation=True,
        source_root=tmp_path,
    )
    second = replace(first, source_path="copy/source.csv", candidate_sha256="b" * 64)
    with pytest.raises(FileExistsError):
        reserve_final_holdout_evaluation(
            manifest=second,
            candidate_sha256="b" * 64,
            explicit_final_evaluation=True,
            source_root=tmp_path,
        )


def test_final_holdout_verified_result_binds_source_candidate_and_completed_ledger(tmp_path: Path) -> None:
    source = tmp_path / "source.csv"
    source.write_text("date,label\nholdout,1\n")
    candidate = {"feature": "signal", "threshold": 0.0}
    candidate_path = tmp_path / "candidate.json"
    candidate_path.write_text(json.dumps(candidate))
    digest = canonical_json_sha256(candidate)
    manifest = build_holdout_manifest(
        source,
        split_column="date",
        holdout_values=["holdout"],
        created_at_utc="2026-09-07T00:00:00Z",
        git_commit=FIXTURE_GIT_COMMIT,
        candidate_sha256=digest,
    )
    token = reserve_final_holdout_evaluation(manifest=manifest, candidate_sha256=digest, explicit_final_evaluation=True)
    output = tmp_path / "result.json"
    write_final_holdout_result(
        manifest=manifest,
        candidate_sha256=digest,
        explicit_final_evaluation=True,
        output_path=output,
        candidate_path=candidate_path,
        reservation=token,
        metrics={"candidate": candidate, "candidate_sha256": digest, "net_pnl": -1.0},
    )
    assert verify_final_holdout_result(output) == (True, ())

    original = output.read_text()
    payload = json.loads(original)
    payload["metrics"]["net_pnl"] = 1000.0
    output.write_text(json.dumps(payload))
    assert not verify_final_holdout_result(output)[0]

    output.write_text(original)
    candidate_path.write_text(json.dumps({**candidate, "threshold": 2.0}))
    assert not verify_final_holdout_result(output)[0]


def test_development_labels_are_purged_when_their_endpoints_cross_holdout(tmp_path: Path) -> None:
    source = tmp_path / "source.csv"
    source.write_text(
        "split,event_time,future_event_time,label\n"
        "train,0,8,1\ntrain,8,10,1\nholdout,10,20,-1\ntrain,20,21,0\n"
    )
    manifest = build_holdout_manifest(
        source,
        split_column="split",
        holdout_values=["holdout"],
        created_at_utc="2026-09-07T00:00:00Z",
        git_commit=FIXTURE_GIT_COMMIT,
    )
    rows = read_development_rows(source, manifest)
    assert [row["event_time"] for row in rows] == ["0", "20"]
    result = write_development_csv(source, manifest, tmp_path / "development.csv")
    assert result.purged_label_rows == 1
    assert result.source_rows == result.development_rows + result.excluded_holdout_rows
    with pytest.raises(ValueError, match="overwrite"):
        write_development_csv(source, manifest, source)


def test_holdout_manifest_is_hash_locked(tmp_path: Path) -> None:
    data = tmp_path / "features.csv"
    manifest_path = tmp_path / "holdout.json"
    data.write_text("source_date,label\n2026-06-01,1\n")

    manifest = build_holdout_manifest(
        data,
        split_column="source_date",
        holdout_values=["2026-06-01"],
        created_at_utc="2026-06-03T00:00:00Z",
        git_commit=FIXTURE_GIT_COMMIT,
    )
    write_holdout_manifest(manifest, manifest_path)

    assert read_holdout_manifest(manifest_path) == manifest
    assert verify_holdout_manifest(manifest)
    assert manifest.dataset_fingerprint == manifest.source_sha256
    assert manifest.date_range == ("2026-06-01", "2026-06-01")
    assert manifest.git_commit
    assert "git-commit" not in manifest.git_commit


def test_holdout_leakage_is_rejected(tmp_path: Path) -> None:
    data = tmp_path / "features.csv"
    data.write_text("source_date,label\n2026-06-01,1\n")
    manifest = build_holdout_manifest(
        data,
        split_column="source_date",
        holdout_values=["2026-06-01"],
        created_at_utc="2026-06-03T00:00:00Z",
        git_commit=FIXTURE_GIT_COMMIT,
    )
    with pytest.raises(ValueError, match="overlaps"):
        assert_no_holdout_leakage(data, manifest, training_values=["2026-06-01"])


def test_development_rows_filter_declared_holdout(tmp_path: Path) -> None:
    data = tmp_path / "features.csv"
    data.write_text("source_date,label\n2026-06-01,1\n2026-06-02,-1\n")
    manifest = build_holdout_manifest(
        data,
        split_column="source_date",
        holdout_values=["2026-06-02"],
        created_at_utc="2026-06-03T00:00:00Z",
        git_commit=FIXTURE_GIT_COMMIT,
    )

    assert [row["source_date"] for row in read_development_rows(data, manifest)] == ["2026-06-01"]
    assert [row["source_date"] for row in read_holdout_rows(data, manifest)] == ["2026-06-02"]


def test_development_csv_is_physically_filtered_and_hash_locked(tmp_path: Path) -> None:
    data = tmp_path / "features.csv"
    development = tmp_path / "development.csv"
    other = tmp_path / "other.csv"
    data.write_text("source_date,label\n2026-06-01,1\n2026-06-02,-1\n")
    other.write_text("source_date,label\n2026-06-01,1\n2026-06-02,-1\n2026-06-03,0\n")
    manifest = build_holdout_manifest(
        data,
        split_column="source_date",
        holdout_values=["2026-06-02"],
        created_at_utc="2026-06-03T00:00:00Z",
        git_commit=FIXTURE_GIT_COMMIT,
    )

    result = write_development_csv(data, manifest, development)
    assert result.source_rows == 2
    assert result.development_rows == 1
    assert result.excluded_holdout_rows == 1
    assert development.read_text() == "source_date,label\n2026-06-01,1\n"

    with pytest.raises(ValueError, match="content hash"):
        write_development_csv(other, manifest, tmp_path / "bad.csv")


def test_manifest_relative_source_and_ancestor_resolution(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    data_dir = repo / "examples" / "fixtures"
    manifest_dir = repo / "artifacts" / "holdout_manifests"
    data_dir.mkdir(parents=True)
    manifest_dir.mkdir(parents=True)
    data = data_dir / "features.csv"
    manifest_path = manifest_dir / "holdout.json"
    data.write_text("source_date,label\n2026-06-01,1\n")
    manifest = build_holdout_manifest(
        data,
        split_column="source_date",
        holdout_values=["2026-06-01"],
        created_at_utc="2026-06-03T00:00:00Z",
        git_commit=FIXTURE_GIT_COMMIT,
        source_root=repo,
    )
    write_holdout_manifest(manifest, manifest_path)

    previous_cwd = Path.cwd()
    try:
        os.chdir(tmp_path)
        assert not verify_holdout_manifest(read_holdout_manifest(manifest_path))
        assert verify_holdout_manifest_file(manifest_path)
        assert holdout_manifest_source_root(manifest_path) == repo.resolve()
    finally:
        os.chdir(previous_cwd)


def test_manifest_verification_rejects_non_hash_git_commit(tmp_path: Path) -> None:
    data = tmp_path / "features.csv"
    data.write_text("source_date,label\n2026-06-01,1\n")
    manifest = build_holdout_manifest(
        data,
        split_column="source_date",
        holdout_values=["2026-06-01"],
        created_at_utc="2026-06-03T00:00:00Z",
        git_commit="test-fixture-commit",
    )
    assert not verify_holdout_manifest(manifest)


def test_final_holdout_result_gates_and_immutability(tmp_path: Path) -> None:
    data = tmp_path / "features.csv"
    output = tmp_path / "holdout_result.json"
    second_output = tmp_path / "second" / "holdout_result.json"
    data.write_text("source_date,label\n2026-06-01,1\n")
    candidate_sha256 = "b" * 64
    manifest = build_holdout_manifest(
        data,
        split_column="source_date",
        holdout_values=["2026-06-01"],
        created_at_utc="2026-06-03T00:00:00Z",
        git_commit=FIXTURE_GIT_COMMIT,
        candidate_sha256=candidate_sha256,
    )

    with pytest.raises(PermissionError):
        write_final_holdout_result(
            manifest=manifest,
            metrics={"macro_f1": 0.0},
            output_path=output,
            explicit_final_evaluation=False,
        )

    with pytest.raises(ValueError, match="requires candidate_sha256"):
        write_final_holdout_result(
            manifest=manifest,
            metrics={"macro_f1": 0.0},
            output_path=output,
            explicit_final_evaluation=True,
        )

    write_final_holdout_result(
        manifest=manifest,
        metrics={"macro_f1": 0.0},
        output_path=output,
        explicit_final_evaluation=True,
        candidate_sha256=candidate_sha256,
    )

    with pytest.raises(FileExistsError):
        write_final_holdout_result(
            manifest=manifest,
            metrics={"macro_f1": 0.1},
            output_path=output,
            explicit_final_evaluation=True,
            candidate_sha256=candidate_sha256,
        )

    with pytest.raises(FileExistsError, match=r"\.final_holdout_locks"):
        write_final_holdout_result(
            manifest=manifest,
            metrics={"macro_f1": 0.1},
            output_path=second_output,
            explicit_final_evaluation=True,
            candidate_sha256=candidate_sha256,
        )

    no_cand = build_holdout_manifest(
        data,
        split_column="source_date",
        holdout_values=["2026-06-01"],
        created_at_utc="2026-06-03T00:00:00Z",
        git_commit=FIXTURE_GIT_COMMIT,
    )
    with pytest.raises(ValueError, match="pre-register candidate_sha256"):
        write_final_holdout_result(
            manifest=no_cand,
            metrics={"macro_f1": 0.0},
            output_path=tmp_path / "third.json",
            explicit_final_evaluation=True,
            candidate_sha256=candidate_sha256,
        )


def test_assert_terminal_holdout_partition_enforces_chronological_disjointness() -> None:
    dev, hold = assert_terminal_holdout_partition(
        ["2024-03-22", "2024-03-21"],
        ["2024-03-24", "2024-03-23"],
    )
    assert dev == ("2024-03-21", "2024-03-22")
    assert hold == ("2024-03-23", "2024-03-24")

    with pytest.raises(ValueError, match="overlaps"):
        assert_terminal_holdout_partition(["2024-03-21", "2024-03-22"], ["2024-03-22", "2024-03-23"])

    with pytest.raises(ValueError, match="strictly follow"):
        assert_terminal_holdout_partition(["2024-03-21", "2024-03-25"], ["2024-03-23", "2024-03-24"])
