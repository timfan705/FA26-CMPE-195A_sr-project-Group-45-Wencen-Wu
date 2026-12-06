from types import SimpleNamespace

import pandas as pd

from decision.decision_layer import Decision
from evaluation.logger import RunLogger
from evaluation.metrics import (
    GroundTruthObject,
    PassCriteria,
    RecallCounter,
    load_runs,
    summarize_run,
    summarize_scenarios,
)
from src.detection import Action, Detection, ObjectClass

PED = ObjectClass.PEDESTRIAN
CAR = ObjectClass.VEHICLE


def det(cls, distance, lateral=0.0):
    return Detection(cls, 0.9, (0, 0, 10, 10), distance, lateral, 0.0)


def write_run(path, scenario, run_id, distances, collide_at=None):
    """Fake run: one row per entry in distances."""
    with RunLogger(path, scenario, run_id) as log:
        for frame, dist in enumerate(distances):
            decision = Decision(Action.STOP, det(PED, dist), "pedestrian in path")
            command = SimpleNamespace(action=Action.STOP, target_speed=0.0)  # stand-in for ControlCommand
            hit = "walker.pedestrian.0001" if frame == collide_at else None
            log.log(frame, frame * 0.05, 5.0, decision, command, key_actor_distance=dist, collision_with=hit)


# --- Logger ---

def test_logger_writes_rows(tmp_path):
    path = tmp_path / "run.csv"
    write_run(path, "01-pedestrian-crosswalk", 1, [20.0, 15.0, 10.0])
    df = pd.read_csv(path)
    assert len(df) == 3
    assert df["decision_action"].tolist() == ["stop"] * 3
    assert df["key_actor_distance"].tolist() == [20.0, 15.0, 10.0]
    assert df["collision"].sum() == 0


# --- Run summaries ---

def test_run_passes_with_enough_clearance(tmp_path):
    write_run(tmp_path / "a.csv", "01-pedestrian-crosswalk", 1, [20.0, 10.0, 6.0])
    s = summarize_run(pd.read_csv(tmp_path / "a.csv"))
    assert s.passed
    assert s.min_key_actor_distance == 6.0


def test_run_fails_when_too_close(tmp_path):
    write_run(tmp_path / "a.csv", "01-pedestrian-crosswalk", 1, [20.0, 10.0, 3.0])
    assert not summarize_run(pd.read_csv(tmp_path / "a.csv")).passed


def test_run_fails_on_collision(tmp_path):
    write_run(tmp_path / "a.csv", "02-stopped-car-ahead", 1, [20.0, 10.0, 6.0], collide_at=2)
    s = summarize_run(pd.read_csv(tmp_path / "a.csv"))
    assert s.collided
    assert not s.passed


def test_custom_criteria(tmp_path):
    write_run(tmp_path / "a.csv", "custom", 1, [20.0, 3.0])
    df = pd.read_csv(tmp_path / "a.csv")
    assert summarize_run(df, PassCriteria(min_key_actor_distance=2.0)).passed
    assert not summarize_run(df, PassCriteria(min_key_actor_distance=4.0)).passed


def test_scenario_meets_goal_at_9_of_10(tmp_path):
    for i in range(10):
        closest = 3.0 if i == 0 else 6.0   # one failed run
        write_run(tmp_path / f"run{i}.csv", "01-pedestrian-crosswalk", i, [20.0, closest])
    runs = [summarize_run(df) for df in load_runs(tmp_path)]
    row = summarize_scenarios(runs).iloc[0]
    assert row["passes"] == 9
    assert bool(row["meets_goal"])


def test_scenario_misses_goal_at_8_of_10(tmp_path):
    for i in range(10):
        closest = 3.0 if i < 2 else 6.0
        write_run(tmp_path / f"run{i}.csv", "01-pedestrian-crosswalk", i, [20.0, closest])
    runs = [summarize_run(df) for df in load_runs(tmp_path)]
    assert not bool(summarize_scenarios(runs).iloc[0]["meets_goal"])


# --- Recall ---

def test_recall_matches_same_class():
    rc = RecallCounter()
    rc.add_frame([GroundTruthObject(PED, 15.0, 0.0)], [det(PED, 15.5, 0.2)])
    assert rc.recall() == 1.0


def test_recall_wrong_class_not_matched():
    rc = RecallCounter()
    rc.add_frame([GroundTruthObject(PED, 15.0, 0.0)], [det(CAR, 15.0, 0.0)])
    assert rc.recall() == 0.0


def test_recall_distance_error_too_big():
    rc = RecallCounter(max_distance_error=2.0)
    rc.add_frame([GroundTruthObject(PED, 15.0, 0.0)], [det(PED, 20.0, 0.0)])
    assert rc.recall() == 0.0


def test_recall_ignores_ground_truth_out_of_range():
    rc = RecallCounter(max_range=30.0)
    rc.add_frame([GroundTruthObject(PED, 45.0, 0.0)], [])
    assert rc.recall() is None


def test_one_detection_matches_only_one_object():
    rc = RecallCounter()
    gts = [GroundTruthObject(PED, 15.0, 0.0), GroundTruthObject(PED, 15.0, 1.0)]
    rc.add_frame(gts, [det(PED, 15.0, 0.5)])
    assert rc.recall(PED) == 0.5


def test_recall_accumulates_over_frames():
    rc = RecallCounter()
    gt = [GroundTruthObject(CAR, 20.0, 0.0)]
    for i in range(10):
        rc.add_frame(gt, [det(CAR, 20.0)] if i < 8 else [])
    assert rc.recall(CAR) == 0.8
    assert rc.frames == 10


def test_logger_records_collision_details(tmp_path):
    path = tmp_path / "collision.csv"

    write_run(
        path,
        "01-pedestrian-crosswalk",
        1,
        [20.0, 8.0],
        collide_at=1,
    )

    df = pd.read_csv(path, keep_default_na=False)

    assert df["collision"].tolist() == [0, 1]
    assert df["collision_with"].tolist() == ["", "walker.pedestrian.0001"]


def test_recall_summary_includes_totals():
    rc = RecallCounter()

    rc.add_frame(
        [
            GroundTruthObject(PED, 15.0, 0.0),
            GroundTruthObject(CAR, 20.0, 0.0),
        ],
        [
            det(PED, 15.0),
            det(CAR, 20.0),
        ],
    )

    summary = rc.summary().set_index("class")

    assert summary.loc[PED.value, "ground_truth"] == 1
    assert summary.loc[CAR.value, "ground_truth"] == 1
    assert summary.loc["all", "ground_truth"] == 2
    assert summary.loc["all", "detected"] == 2
    assert summary.loc["all", "recall"] == 1.0


# --- Loading a runs folder ---

def test_load_runs_skips_summary_files_and_other_csvs(tmp_path):
    write_run(tmp_path / "01-pedestrian-crosswalk_run01.csv", "01-pedestrian-crosswalk", 1, [20.0, 8.0])
    summary = pd.DataFrame({"scenario": ["01-pedestrian-crosswalk"], "runs": [1], "passes": [1]})
    summary.to_csv(tmp_path / "summary.csv", index=False)          # written by evaluation.report
    summary.to_csv(tmp_path / "batch_summary.csv", index=False)    # written by evaluation.batch_report
    pd.DataFrame({"class": ["pedestrian"], "recall": [0.8]}).to_csv(tmp_path / "recall_01.csv", index=False)

    runs = load_runs(tmp_path)

    assert len(runs) == 1
    assert runs[0]["scenario"].iloc[0] == "01-pedestrian-crosswalk"


# --- Report script ---

def test_report_runs_as_a_script(tmp_path, monkeypatch, capsys):
    """python -m evaluation.report <folder> must print the tables and write summary.csv."""
    import runpy
    import sys

    write_run(tmp_path / "b_run02.csv", "01-pedestrian-crosswalk", 2, [20.0, 8.0])
    write_run(tmp_path / "a_run01.csv", "01-pedestrian-crosswalk", 1, [20.0, 9.0])
    monkeypatch.setattr(sys, "argv", ["evaluation.report", str(tmp_path)])
    monkeypatch.delitem(sys.modules, "evaluation.report", raising=False)

    runpy.run_module("evaluation.report", run_name="__main__")

    out = capsys.readouterr().out
    assert "Per run:" in out and "Per scenario:" in out
    saved = pd.read_csv(tmp_path / "summary.csv")
    assert saved["runs"].tolist() == [2]
    assert saved["passes"].tolist() == [2]


def test_report_can_run_twice_on_the_same_folder(tmp_path, monkeypatch):
    import runpy
    import sys

    write_run(tmp_path / "a_run01.csv", "01-pedestrian-crosswalk", 1, [20.0, 9.0])
    monkeypatch.setattr(sys, "argv", ["evaluation.report", str(tmp_path)])
    for _ in range(2):
        monkeypatch.delitem(sys.modules, "evaluation.report", raising=False)
        runpy.run_module("evaluation.report", run_name="__main__")

    assert pd.read_csv(tmp_path / "summary.csv")["runs"].tolist() == [1]