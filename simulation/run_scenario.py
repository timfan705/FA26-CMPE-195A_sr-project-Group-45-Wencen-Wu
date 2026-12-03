"""Run a scenario end to end in CARLA, N times, logging every run.

Each tick: sensors -> YOLO -> LiDAR fusion -> tracker -> decide -> controller -> driver -> logger.
Also measures frame rate (Goal 1) and detection recall vs ground truth (Goal 2).

Usage (CARLA server running, from repo root, with <CARLA_ROOT>/PythonAPI/carla on PYTHONPATH):
    python -m simulation.run_scenario 01-pedestrian-crosswalk --runs 10
Then summarize pass rates:
    python -m evaluation.report results\runs
"""

import argparse
import os
import time
from pathlib import Path

import carla

from control.carla_driver import CarlaDriver
from control.controller import ControlConfig, Controller
from decision.decision_layer import decide
from evaluation.logger import RunLogger
from evaluation.metrics import RecallCounter
from perception.adjacent_lane import is_adjacent_lane_clear
from perception.detector import Detector, carla_image_to_bgr
from perception.fusion import fuse, intrinsics_from_camera, lidar_to_array, sensor_matrices
from perception.tracker import Tracker
from scenarios import SCENARIOS
from simulation.ground_truth import ground_truth_from_world
from simulation.sensors import CAMERA_MOUNT, LIDAR_MOUNT, SensorConfig, SensorRig, vehicle_speed

DT = 0.05  # seconds per tick (20 Hz)


def set_sync(world, enabled: bool):
    settings = world.get_settings()
    settings.synchronous_mode = enabled
    settings.fixed_delta_seconds = DT if enabled else None
    world.apply_settings(settings)


def follow_with_spectator(world, ego):
    """Put the CARLA window camera behind the ego so you can watch the run."""
    tf = ego.get_transform()
    f = tf.get_forward_vector()
    loc = carla.Location(x=tf.location.x - 8 * f.x, y=tf.location.y - 8 * f.y, z=tf.location.z + 4)
    world.get_spectator().set_transform(carla.Transform(loc, carla.Rotation(pitch=-15, yaw=tf.rotation.yaw)))


def run_once(client, scenario_cls, run_id, detector, recall, out_dir, spectator=True):
    world = client.get_world()
    set_sync(world, True)
    scenario = scenario_cls(world)
    rig = None
    tick_seconds = []
    collided = None

    try:
        ego = scenario.spawn_ego()
        world.tick()  # ego location is only valid after a tick in sync mode
        scenario.setup(ego)
        rig = SensorRig(world, ego, DT, SensorConfig())

        lidar_to_camera, lidar_to_vehicle = sensor_matrices(CAMERA_MOUNT, LIDAR_MOUNT)
        K = intrinsics_from_camera(rig.camera)
        tracker = Tracker(DT)
        controller = Controller(ControlConfig(cruise_speed=scenario.config.ego_target_speed))
        driver = CarlaDriver(ego)

        log_path = Path(out_dir) / f"{scenario.config.name}_run{run_id:02d}.csv"
        max_ticks = int(scenario.config.timeout_s / DT)

        with RunLogger(log_path, scenario.config.name, run_id) as log:
            for i in range(max_ticks):
                start = time.perf_counter()

                frame = world.tick()
                image, sweep = rig.get(frame)
                scenario.tick(ego)
                speed = vehicle_speed(ego)

                boxes = detector.detect(carla_image_to_bgr(image))
                detections = fuse(boxes, lidar_to_array(sweep), lidar_to_camera, lidar_to_vehicle, K)
                detections = tracker.update(detections, speed)

                decision = decide(detections, adjacent_lane_clear=is_adjacent_lane_clear(world, ego))
                command = controller.step(decision, speed)
                driver.apply(command)

                recall.add_frame(ground_truth_from_world(world, ego), detections)
                collided, invaded = rig.pop_events()
                log.log(i, i * DT, speed, decision, command,
                        key_actor_distance=scenario.key_actor_distance(ego),
                        collision_with=collided, lane_invasion=invaded)

                if spectator:
                    follow_with_spectator(world, ego)
                tick_seconds.append(time.perf_counter() - start)

                if collided:
                    print(f"  collision with {collided}, ending run")
                    break
    finally:
        set_sync(world, False)  # always, or the server freezes waiting for ticks
        if rig:
            rig.destroy()
        scenario.cleanup()

    fps = len(tick_seconds) / sum(tick_seconds) if tick_seconds else 0.0
    print(f"  run {run_id}: {len(tick_seconds)} ticks, {fps:.1f} FPS, collision={collided or 'none'}")
    return fps


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("scenario", choices=sorted(SCENARIOS))
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--out", default=os.path.join("results", "runs"))
    parser.add_argument("--no-spectator", action="store_true", help="don't move the CARLA window camera")
    args = parser.parse_args()

    scenario_cls = SCENARIOS[args.scenario]
    client = carla.Client(os.getenv("CARLA_HOST", "localhost"), 2000)
    client.set_timeout(60.0)

    if not client.get_world().get_map().name.endswith(scenario_cls.config.town):
        print(f"Loading {scenario_cls.config.town}...")
        client.load_world(scenario_cls.config.town)

    detector = Detector()  # load YOLO once, reuse for every run
    recall = RecallCounter()
    fps_per_run = []

    for run_id in range(1, args.runs + 1):
        print(f"{args.scenario}: run {run_id}/{args.runs}")
        fps_per_run.append(run_once(client, scenario_cls, run_id, detector, recall, args.out, not args.no_spectator))

    print(f"\nAverage FPS: {sum(fps_per_run) / len(fps_per_run):.1f} (goal: 10+)")
    print(f"Recall over {recall.frames} frames (goal: 80%+ within 30 m):")
    summary = recall.summary()
    print(summary.to_string(index=False))
    out = Path(args.out).parent / f"recall_{args.scenario}.csv"  # outside runs/ so the report skips it
    out.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out, index=False)
    print(f"Saved {out}\nNext: python -m evaluation.report {args.out}")


if __name__ == "__main__":
    main()