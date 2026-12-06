import pandas as pd

from evaluation.batch_report import build_batch_report


def write_run(path, scenario, run_id, distances, collisions=None):
    if collisions is None:
        collisions = [0] * len(distances)

    pd.DataFrame(
        {
            "scenario": [scenario] * len(distances),
            "run_id": [run_id] * len(distances),
            "frame": list(range(len(distances))),
            "key_actor_distance": distances,
            "collision": collisions,
        }
    ).to_csv(path, index=False)


def test_batch_report_counts_successful_runs(tmp_path):
    write_run(
        tmp_path / "pedestrian.csv",
        "01-pedestrian-crosswalk",
        1,
        [20.0, 8.0],
    )

    report = build_batch_report(tmp_path)

    row = report.iloc[0]

    assert row["scenario"] == "01-pedestrian-crosswalk"
    assert row["runs"] == 1
    assert row["passes"] == 1
    assert row["pass_rate"] == 1.0
    assert row["collisions"] == 0
    assert bool(row["meets_goal"])


def test_batch_report_detects_collision(tmp_path):
    write_run(
        tmp_path / "stopped_car.csv",
        "02-stopped-car-ahead",
        1,
        [20.0, 5.0],
        collisions=[0, 1],
    )

    report = build_batch_report(tmp_path)

    row = report.iloc[0]

    assert row["runs"] == 1
    assert row["passes"] == 0
    assert row["collisions"] == 1
    assert row["pass_rate"] == 0.0
    assert not bool(row["meets_goal"])


def test_batch_report_can_run_twice_on_the_same_folder(tmp_path):
    """The report is saved into the runs folder, so the second run must not read it as a run log."""
    write_run(tmp_path / "pedestrian.csv", "01-pedestrian-crosswalk", 1, [20.0, 8.0])

    first = build_batch_report(tmp_path)
    first.to_csv(tmp_path / "batch_summary.csv", index=False)   # what main() does by default
    second = build_batch_report(tmp_path)

    assert second["runs"].tolist() == [1]
    assert second.equals(first)


def test_batch_report_rejects_empty_folder(tmp_path):
    try:
        build_batch_report(tmp_path)
        assert False, "Expected ValueError for an empty folder"
    except ValueError as error:
        assert "No usable run CSVs found" in str(error)