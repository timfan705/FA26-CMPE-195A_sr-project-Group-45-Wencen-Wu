"""Run a scenario end to end in CARLA, N times, logging every run.

Each tick: sensors -> YOLO -> LiDAR fusion -> tracker -> decide -> controller -> driver -> logger.
Also measures frame rate (Goal 1) and detection recall vs ground truth (Goal 2).

Usage (CARLA server running, from repo root, with <CARLA_ROOT>/PythonAPI/carla on PYTHONPATH):
    python -m simulation.run_scenario 01-pedestrian-crosswalk --runs 10
Then summarize pass rates:
    python -m evaluation.report results\runs
Watch a run live (camera + LiDAR top view) and save it as a video:
    python -m simulation.run_scenario 03-cyclist-in-lane --view --record
"""

import argparse
import os
import time
from pathlib import Path

import carla
import numpy as np

from control.carla_driver import CarlaDriver
from control.controller import ControlConfig, Controller
from decision.decision_layer import decide
from evaluation.logger import RunLogger
from evaluation.metrics import RecallCounter
from perception.adjacent_lane import is_adjacent_lane_clear
from perception.detector import Detector, carla_image_to_bgr
from perception.fusion import fuse, intrinsics_from_camera, lidar_to_array, sensor_matrices, transform_points
from perception.tracker import Tracker
from scenarios import SCENARIOS
from simulation.debug_view import draw_overlay, hud_lines
from simulation.ground_truth import ground_truth_from_world, world_to_ego
from simulation.sensors import CAMERA_MOUNT, LIDAR_MOUNT, SensorConfig, SensorRig, vehicle_speed
from simulation.viewer import Viewer, average_fps
from perception.fusion import (clean_lidar_points, fuse, intrinsics_from_camera, lidar_to_array, sensor_matrices, transform_points,)

DT = 0.05  # seconds per tick (20 Hz)


def set_sync(world, enabled: bool):
    settings = world.get_settings()
    settings.synchronous_mode = enabled
    settings.fixed_delta_seconds = DT if enabled else None
    world.apply_settings(settings)


def follow_with_spectator(world, ego):
    """Put the CARLA window camera behind the ego so you can watch the run.

    The transform set here is drawn on the next tick, by which time the ego has moved on,
    so aim at where the ego will be then. Otherwise the camera trails by one frame.
    """
    tf = ego.get_transform()
    f = tf.get_forward_vector()
    v = ego.get_velocity()
    loc = carla.Location(x=tf.location.x + v.x * DT - 8 * f.x, y=tf.location.y + v.y * DT - 8 * f.y,
                         z=tf.location.z + 4)
    world.get_spectator().set_transform(carla.Transform(loc, carla.Rotation(pitch=-15, yaw=tf.rotation.yaw)))


def save_frame(folder, tick, bgr, detections, decision, command, speed, key_distance):
    import cv2

    lines = hud_lines(command.action.value, decision.reason, speed, command.target_speed, key_distance)
    target_bbox = decision.target.bbox if decision.target else None
    folder.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(folder / f"frame_{tick:04d}.jpg"), draw_overlay(bgr, detections, lines, target_bbox))


def planned_path_in_ego_frame(driver, ego) -> np.ndarray:
    """The agent's upcoming route as (N, 2) points in the ego frame (x forward, y right)."""
    route = driver.planned_route()
    if not route:
        return np.empty((0, 2))
    return world_to_ego(np.array(route, dtype=float), ego.get_transform().get_inverse_matrix())[:, :2]


def run_once(client, scenario_cls, run_id, detector, recall, out_dir, spectator=True, save_frames=0,
             view=False, record_path=None):
    world = client.get_world()
    set_sync(world, True)
    scenario = scenario_cls(world)
    rig = None
    viewer = None
    tick_seconds = []
    collided = None

    try:
        ego = scenario.spawn_ego()
        world.tick()  # ego location is only valid after a tick in sync mode
        scenario.setup(ego)
        watching = bool(view or record_path)
        rig = SensorRig(world, ego, DT, SensorConfig(), chase_camera=watching)

        lidar_to_camera, lidar_to_vehicle = sensor_matrices(CAMERA_MOUNT, LIDAR_MOUNT)
        K = intrinsics_from_camera(rig.camera)
        tracker = Tracker(DT)
        controller = Controller(ControlConfig(cruise_speed=scenario.config.ego_target_speed))
        driver = CarlaDriver(ego)
        if watching:
            vehicle_to_camera = np.linalg.inv(np.array(CAMERA_MOUNT.get_matrix()))
            viewer = Viewer(vehicle_to_camera, K, show=view, record_path=record_path, fps=1.0 / DT,
                            title=scenario.config.name)

        log_path = Path(out_dir) / f"{scenario.config.name}_run{run_id:02d}.csv"
        max_ticks = int(scenario.config.timeout_s / DT)

        with RunLogger(log_path, scenario.config.name, run_id) as log:
            for i in range(max_ticks):
                start = time.perf_counter()

                frame = world.tick()
                image, sweep = rig.get(frame)
                scenario.tick(ego)
                speed = vehicle_speed(ego)

                bgr = carla_image_to_bgr(image)
                #--- from the imported snippet in perception/fusion.py ---
                points = clean_lidar_points(lidar_to_array(sweep), max_range=SensorConfig().lidar_range)
                boxes = detector.detect(bgr)
                detections = fuse(boxes, points, lidar_to_camera, lidar_to_vehicle, K)
                detections = tracker.update(detections, speed)

                decision = decide(detections, adjacent_lane_clear=is_adjacent_lane_clear(world, ego))
                command = controller.step(decision, speed)
                control = driver.apply(command)

                recall.add_frame(ground_truth_from_world(world, ego), detections)
                collided, invaded = rig.pop_events()
                log.log(i, i * DT, speed, decision, command,
                        key_actor_distance=scenario.key_actor_distance(ego),
                        collision_with=collided, lane_invasion=invaded)

                if spectator:
                    follow_with_spectator(world, ego)
                tick_seconds.append(time.perf_counter() - start)

                # Everything below is display only and runs after the timer, so it doesn't count against FPS
                if save_frames and i % save_frames == 0:
                    save_frame(Path(out_dir).parent / "frames" / f"{scenario.config.name}_run{run_id:02d}", i,
                               bgr, detections, decision, command, speed, scenario.key_actor_distance(ego))
                if viewer:
                    viewer.update(bgr, transform_points(points, lidar_to_vehicle), detections, decision, command,
                                  control, speed, scenario.key_actor_distance(ego),
                                  planned_path_in_ego_frame(driver, ego), average_fps(tick_seconds),
                                  chase_bgr=carla_image_to_bgr(rig.get_chase(frame)))

                if collided:
                    print(f"  collision with {collided}, ending run")
                    break
    finally:
        if viewer:
            viewer.close()
        # Tear down while still in sync mode and tick once so the server processes it.
        # Destroying sensors with the server free-running crashed the server once (Dec 2).
        try:
            if rig:
                rig.destroy()
            scenario.cleanup()
            world.tick()
        finally:
            set_sync(world, False)  # always, or the server freezes waiting for ticks

    fps = len(tick_seconds) / sum(tick_seconds) if tick_seconds else 0.0
    spread = ""
    if tick_seconds:
        ordered = sorted(tick_seconds)
        median_ms, p95_ms = (1000 * ordered[int(q * (len(ordered) - 1))] for q in (0.5, 0.95))
        spread = f" (tick median {median_ms:.0f} ms, 95% under {p95_ms:.0f} ms, worst {1000 * ordered[-1]:.0f} ms)"
    print(f"  run {run_id}: {len(tick_seconds)} ticks, {fps:.1f} FPS{spread}, collision={collided or 'none'}")
    return fps


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("scenario", choices=sorted(SCENARIOS))
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--out", default=os.path.join("results", "runs"))
    parser.add_argument("--no-spectator", action="store_true", help="don't move the CARLA window camera")
    parser.add_argument("--save-frames", type=int, default=0, metavar="N",
                        help="save every Nth camera frame of run 1, with boxes and the decision drawn on it, "
                             "to results\\frames")
    parser.add_argument("--view", action="store_true",
                        help="open a live window: car view, ego camera with detections and readout, and a LiDAR "
                             "top view. Adds a third-person camera, so FPS reads lower than a plain run")
    parser.add_argument("--record", action="store_true",
                        help="save that same view for run 1 as results\\video\\<scenario>.mp4 (works without --view)")
    args = parser.parse_args()

    scenario_cls = SCENARIOS[args.scenario]
    client = carla.Client(os.getenv("CARLA_HOST", "localhost"), 2000)
    client.set_timeout(60.0)

    if not client.get_world().get_map().name.endswith(scenario_cls.config.town):
        print(f"Loading {scenario_cls.config.town}...")
        client.load_world(scenario_cls.config.town)

    world = client.get_world()
    world.set_weather(carla.WeatherParameters.ClearNoon)  # every scenario spec says ClearNoon

    if scenario_cls.hidden_map_layers:
        for layer in scenario_cls.hidden_map_layers:
            world.unload_map_layer(layer)
        time.sleep(2.0)  # layers unload in the background

    detector = Detector()  # load YOLO once, reuse for every run
    # First inference takes seconds (CUDA start-up). Do it now, or the first tick of run 1 freezes.
    cfg = SensorConfig()
    detector.detect(np.zeros((cfg.image_height, cfg.image_width, 3), dtype=np.uint8))
    recall = RecallCounter()
    fps_per_run = []
    video = Path(args.out).parent / "video" / f"{args.scenario}.mp4"

    for run_id in range(1, args.runs + 1):
        print(f"{args.scenario}: run {run_id}/{args.runs}")
        fps_per_run.append(run_once(client, scenario_cls, run_id, detector, recall, args.out, not args.no_spectator,
                                    save_frames=args.save_frames if run_id == 1 else 0, view=args.view,
                                    record_path=video if args.record and run_id == 1 else None))

    print(f"\nAverage FPS: {sum(fps_per_run) / len(fps_per_run):.1f} (goal: 10+)")
    print(f"Recall over {recall.frames} frames (goal: 80%+ within 30 m):")
    summary = recall.summary()
    print(summary.to_string(index=False))
    out = Path(args.out).parent / f"recall_{args.scenario}.csv"  # outside runs/ so the report skips it
    out.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out, index=False)
    if args.record:
        print(f"Saved {video}")
    print(f"Saved {out}\nNext: python -m evaluation.report {args.out}")


if __name__ == "__main__":
    main()
