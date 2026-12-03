"""Live demo window: the ego camera with detections and a driving readout, next to a
top-down LiDAR view with the detections and the planned path.

Everything is drawn on copies after the pipeline has run, so it never changes what YOLO
sees. (Drawing in the CARLA world with world.debug does show up in the camera image.)

Used by run_scenario --view and --record.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np

from perception.fusion import project_to_image, transform_points
from simulation.debug_view import CLASS_COLORS, draw_overlay, hud_lines
from src.detection import Detection

EGO_LENGTH_M = 4.7
EGO_WIDTH_M = 1.9
PATH_COLOR = (80, 220, 60)      # BGR green
GROUND_MAX_Z = 0.25             # m above the vehicle origin; lower points count as road surface


@dataclass(frozen=True)
class TopViewConfig:
    size_px: int = 720          # square image
    ahead_m: float = 45.0       # shown in front of the ego
    behind_m: float = 15.0      # shown behind the ego

    @property
    def px_per_m(self) -> float:
        return self.size_px / (self.ahead_m + self.behind_m)


# ---------- Pure helpers (unit tested) ----------

def to_top_view(x_forward, y_right, cfg: TopViewConfig = TopViewConfig()):
    """Vehicle frame (x forward, y right, meters) -> top-view pixels (u right, v down). Forward is up."""
    x_forward, y_right = np.asarray(x_forward, dtype=float), np.asarray(y_right, dtype=float)
    u = cfg.size_px / 2.0 + y_right * cfg.px_per_m
    v = (cfg.ahead_m - x_forward) * cfg.px_per_m
    return u, v


def height_colors(z: np.ndarray) -> np.ndarray:
    """BGR color per point from its height: road surface dim, then green -> yellow -> red by 2.5 m."""
    z = np.asarray(z, dtype=float)
    t = np.clip((z - GROUND_MAX_Z) / (2.5 - GROUND_MAX_Z), 0.0, 1.0)
    colors = np.empty((len(z), 3), dtype=np.uint8)
    colors[:, 0] = 40
    colors[:, 1] = (np.clip(2.0 - 2.0 * t, 0.0, 1.0) * 255).astype(np.uint8)
    colors[:, 2] = (np.clip(2.0 * t, 0.0, 1.0) * 255).astype(np.uint8)
    colors[z < GROUND_MAX_Z] = (110, 85, 60)
    return colors


def path_band(path_xy: np.ndarray, half_width: float = 0.9):
    """Left and right edges of a strip around a path, each (N, 2), in the same frame as the path."""
    path_xy = np.asarray(path_xy, dtype=float)
    if len(path_xy) < 2:
        return np.empty((0, 2)), np.empty((0, 2))
    step = np.gradient(path_xy, axis=0)
    length = np.linalg.norm(step, axis=1, keepdims=True)
    length[length == 0] = 1.0
    heading = step / length
    left_normal = np.stack([heading[:, 1], -heading[:, 0]], axis=1)  # y is to the right, so left = (dy, -dx)
    return path_xy + half_width * left_normal, path_xy - half_width * left_normal


def densify_path(path_xy: np.ndarray, step: float = 1.0) -> np.ndarray:
    """Start the path at the ego (0, 0) and resample it every `step` meters.

    The agent's first waypoint is several meters ahead and waypoints are 2 m apart, which
    leaves a gap in front of the car when the path is drawn on the camera image.
    """
    path_xy = np.asarray(path_xy, dtype=float).reshape(-1, 2)
    path_xy = path_xy[path_xy[:, 0] > 0.0]            # waypoints already behind the ego
    pts = np.vstack([[0.0, 0.0], path_xy])
    if len(pts) < 2:
        return np.empty((0, 2))
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    along = np.concatenate([[0.0], np.cumsum(seg)])
    if along[-1] <= 0:
        return np.empty((0, 2))
    samples = np.arange(0.0, along[-1] + 1e-9, step)
    return np.stack([np.interp(samples, along, pts[:, 0]), np.interp(samples, along, pts[:, 1])], axis=1)


def trim_path(path_xy: np.ndarray, max_forward: float) -> np.ndarray:
    """Keep the part of the path that is less than max_forward meters ahead."""
    path_xy = np.asarray(path_xy, dtype=float).reshape(-1, 2)
    return path_xy[path_xy[:, 0] <= max_forward]


def project_ground_points(points_xy: np.ndarray, vehicle_to_camera: np.ndarray, K: np.ndarray,
                          min_depth: float = 2.0) -> np.ndarray:
    """Project road-level points (vehicle frame x, y; z = 0) into the camera image. Returns (M, 2) pixels.

    Points closer than min_depth in front of the camera are dropped (they project far outside the image).
    """
    points_xy = np.asarray(points_xy, dtype=float)
    if len(points_xy) == 0:
        return np.empty((0, 2))
    xyz = np.hstack([points_xy, np.zeros((len(points_xy), 1))])
    cam = transform_points(xyz, vehicle_to_camera)
    uv, _ = project_to_image(cam, K)
    return uv[cam[:, 0] > min_depth]


def average_fps(tick_seconds: Sequence[float], window: int = 20) -> float:
    """Frame rate over the last `window` ticks."""
    recent = list(tick_seconds)[-window:]
    total = sum(recent)
    return len(recent) / total if total > 0 else 0.0


# ---------- Drawing ----------

def draw_top_view(points_vehicle: np.ndarray, detections: List[Detection], path_xy: np.ndarray,
                  cfg: TopViewConfig = TopViewConfig()) -> np.ndarray:
    """Top-down picture of the LiDAR sweep around the ego, with detections and the planned path."""
    import cv2

    size = cfg.size_px
    img = np.full((size, size, 3), (38, 22, 12), dtype=np.uint8)

    # 10 m grid
    for meters in range(-int(cfg.behind_m), int(cfg.ahead_m) + 1, 10):
        _, v = to_top_view(meters, 0.0, cfg)
        cv2.line(img, (0, int(v)), (size, int(v)), (70, 48, 30), 1)
    half_width_m = size / cfg.px_per_m / 2.0
    for meters in range(-int(half_width_m // 10) * 10, int(half_width_m) + 1, 10):
        u, _ = to_top_view(0.0, meters, cfg)
        cv2.line(img, (int(u), 0), (int(u), size), (70, 48, 30), 1)

    # LiDAR points, lowest first so obstacles are drawn over the road surface
    if len(points_vehicle):
        pts = points_vehicle[np.argsort(points_vehicle[:, 2])]
        u, v = to_top_view(pts[:, 0], pts[:, 1], cfg)
        u, v = u.astype(int), v.astype(int)
        ok = (u >= 0) & (u < size - 1) & (v >= 0) & (v < size - 1)
        u, v, colors = u[ok], v[ok], height_colors(pts[ok, 2])
        for du, dv in ((0, 0), (1, 0), (0, 1), (1, 1)):  # 2x2 px per point
            img[v + dv, u + du] = colors

    # Planned path
    if len(path_xy) >= 2:
        u, v = to_top_view(path_xy[:, 0], path_xy[:, 1], cfg)
        line = np.stack([u, v], axis=1).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(img, [line], False, PATH_COLOR, 4, cv2.LINE_AA)

    # Ego
    u, v = to_top_view([EGO_LENGTH_M / 2, -EGO_LENGTH_M / 2], [-EGO_WIDTH_M / 2, EGO_WIDTH_M / 2], cfg)
    cv2.rectangle(img, (int(u[0]), int(v[0])), (int(u[1]), int(v[1])), (255, 255, 255), -1)

    # Detections
    for d in detections:
        u, v = to_top_view(d.distance, d.lateral_offset, cfg)
        center = (int(u), int(v))
        color = CLASS_COLORS[d.object_class]
        cv2.circle(img, center, 9, color, 2, cv2.LINE_AA)
        cv2.putText(img, f"{d.object_class.value} {d.distance:.0f} m", (center[0] + 13, center[1] + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    cv2.putText(img, "LiDAR top view (10 m grid)", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def draw_path_on_camera(image_bgr: np.ndarray, path_xy: np.ndarray, vehicle_to_camera: np.ndarray, K: np.ndarray) -> None:
    """Shade the planned path on the road in the camera image, in place."""
    import cv2

    left, right = path_band(path_xy)
    left_px = project_ground_points(left, vehicle_to_camera, K)
    right_px = project_ground_points(right, vehicle_to_camera, K)
    if len(left_px) < 2 or len(right_px) < 2:
        return
    polygon = np.vstack([left_px, right_px[::-1]]).astype(np.int32)
    shade = image_bgr.copy()
    cv2.fillPoly(shade, [polygon], PATH_COLOR)
    cv2.addWeighted(shade, 0.3, image_bgr, 0.7, 0, dst=image_bgr)


def draw_control_bars(image_bgr: np.ndarray, throttle: float, brake: float, steer: float, fps: float) -> None:
    """Throttle, brake and steering bars plus the frame rate, bottom-left, in place."""
    import cv2

    h = image_bgr.shape[0]
    x0, width, bar_h = 16, 220, 14
    rows = [("throttle", throttle, (80, 220, 60)), ("brake", brake, (60, 60, 230))]
    for i, (name, value, color) in enumerate(rows):
        y = h - 116 + i * 26
        cv2.rectangle(image_bgr, (x0 + 90, y), (x0 + 90 + width, y + bar_h), (255, 255, 255), 1)
        cv2.rectangle(image_bgr, (x0 + 90, y), (x0 + 90 + int(width * float(np.clip(value, 0, 1))), y + bar_h), color, -1)
        _text(image_bgr, name, (x0, y + 12))
    y = h - 116 + 2 * 26
    mid = x0 + 90 + width // 2
    cv2.rectangle(image_bgr, (x0 + 90, y), (x0 + 90 + width, y + bar_h), (255, 255, 255), 1)
    cv2.rectangle(image_bgr, (mid, y), (mid + int(width / 2 * float(np.clip(steer, -1, 1))), y + bar_h), (230, 200, 60), -1)
    _text(image_bgr, "steer", (x0, y + 12))
    _text(image_bgr, f"pipeline {fps:.0f} FPS", (x0, h - 14))


def _text(image_bgr: np.ndarray, text: str, origin) -> None:
    """White text on a dark tab, readable on any background."""
    import cv2

    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    x, y = origin
    cv2.rectangle(image_bgr, (x - 3, y - th - 4), (x + tw + 3, y + 5), (30, 30, 30), -1)
    cv2.putText(image_bgr, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)


def compose(camera_panel: np.ndarray, top_view: np.ndarray) -> np.ndarray:
    """Camera on the left, top view on the right, same height."""
    import cv2

    h = camera_panel.shape[0]
    if top_view.shape[0] != h:
        top_view = cv2.resize(top_view, (int(top_view.shape[1] * h / top_view.shape[0]), h))
    return np.hstack([camera_panel, top_view])


def compose_three(chase: np.ndarray, camera_panel: np.ndarray, top_view: np.ndarray, title: str, status: str) -> np.ndarray:
    """1920x1080 frame: chase view over the ego camera on the left, LiDAR top view on the right.

    top_view must be 960x960. The strip under it shows the scenario name and the current action.
    """
    import cv2

    frame = np.full((1080, 1920, 3), (38, 22, 12), dtype=np.uint8)
    frame[0:540, 0:960] = cv2.resize(chase, (960, 540), interpolation=cv2.INTER_AREA)
    frame[540:1080, 0:960] = cv2.resize(camera_panel, (960, 540), interpolation=cv2.INTER_AREA)
    frame[0:960, 960:1920] = top_view
    cv2.line(frame, (960, 0), (960, 1080), (90, 70, 50), 2)
    cv2.line(frame, (0, 540), (960, 540), (90, 70, 50), 2)
    _text(frame, "Car view", (12, 26))
    _text(frame, "Ego camera", (838, 566))
    cv2.putText(frame, title, (980, 1002), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.putText(frame, status, (980, 1048), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2, cv2.LINE_AA)
    return frame


# ---------- The window ----------

class Viewer:
    def __init__(self, vehicle_to_camera: np.ndarray, K: np.ndarray, show: bool = True,
                 record_path: Optional[Path] = None, fps: float = 20.0, window: str = "AutoBots", scale: float = 0.75,
                 title: str = ""):
        """show: open a window. record_path: also write every frame to this .mp4 at the simulation rate,
        so the video plays smoothly at real speed even when the live window does not.
        title: shown under the top view, normally the scenario name."""
        import cv2

        self._cv2 = cv2
        self.title = title
        self.vehicle_to_camera = vehicle_to_camera
        self.K = K
        self.show_window = show
        self.window = window
        self.scale = scale
        self.record_path = Path(record_path) if record_path else None
        self.fps = fps
        self._writer = None
        if show:
            cv2.namedWindow(window, cv2.WINDOW_NORMAL)

    def update(self, image_bgr, points_vehicle, detections, decision, command, control, speed,
               key_distance, path_xy, pipeline_fps, chase_bgr=None) -> np.ndarray:
        """Draw one frame. With chase_bgr (third-person image) the frame has three panels, else two."""
        cv2 = self._cv2
        lines = hud_lines(command.action.value, decision.reason, speed, command.target_speed, key_distance)
        target_bbox = decision.target.bbox if decision.target else None
        camera = image_bgr.copy()
        path_xy = densify_path(path_xy)
        on_road = path_xy
        if decision.target is not None and command.lane_change is None and command.action.value != "avoid":
            on_road = trim_path(path_xy, decision.target.distance - 1.0)  # stop the shading short of the object
        draw_path_on_camera(camera, on_road, self.vehicle_to_camera, self.K)
        camera = draw_overlay(camera, detections, lines, target_bbox)
        draw_control_bars(camera, control.throttle, control.brake, control.steer, pipeline_fps)
        if chase_bgr is None:
            frame = compose(camera, draw_top_view(points_vehicle, detections, path_xy))
        else:
            top = draw_top_view(points_vehicle, detections, path_xy, TopViewConfig(size_px=960))
            frame = compose_three(chase_bgr, camera, top, self.title, lines[0])

        if self.record_path is not None:
            if self._writer is None:
                self.record_path.parent.mkdir(parents=True, exist_ok=True)
                self._writer = cv2.VideoWriter(str(self.record_path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps,
                                               (frame.shape[1], frame.shape[0]))
            self._writer.write(frame)
        if self.show_window:
            if not getattr(self, "_sized", False):
                cv2.resizeWindow(self.window, int(frame.shape[1] * self.scale), int(frame.shape[0] * self.scale))
                self._sized = True
            cv2.imshow(self.window, frame)
            cv2.waitKey(1)
        return frame

    def close(self):
        if self._writer is not None:
            self._writer.release()
            self._writer = None
        if self.show_window:
            self._cv2.destroyWindow(self.window)
