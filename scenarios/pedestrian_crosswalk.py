"""Scenario 01: pedestrian crosses in front of the ego (docs/scenarios/01-pedestrian-crosswalk.md).

The pedestrian waits just off the right edge of the ego lane and walks across
when the ego gets within trigger_distance_m. Placement is relative to the ego
start, so pick a spawn index where this lines up with a real crosswalk if you
want one.
"""

import carla

from scenarios.base import Scenario, ScenarioConfig


class PedestrianCrosswalk(Scenario):
    config = ScenarioConfig(
        name="01-pedestrian-crosswalk",
        town="Town10HD_Opt",        # the map the server boots into
        ego_spawn_index=69,         # x=-28.6 y=140.5 yaw=0.4, 95 m straight, curb lane (index is for the _Opt map)
        ego_target_speed=8.33,      # 30 km/h
        timeout_s=30.0,
    )
    # This street has parked cars along the curb that hide the waiting pedestrian until they
    # step into the lane. The spec has the pedestrian visible on the curb, so remove them.
    hidden_map_layers = (carla.MapLayer.ParkedVehicles,)
    crossing_distance_m = 50.0      # crossing point ahead of the ego start
    curb_offset_m = 1.5             # how far past the lane edge the pedestrian waits
    trigger_distance_m = 25.0       # start walking when the ego is this close
    walk_speed = 1.4                # m/s

    def setup(self, ego):
        wp = self._waypoint_ahead(self.crossing_distance_m)
        tf = wp.transform
        right = tf.get_right_vector()
        offset = wp.lane_width / 2.0 + self.curb_offset_m

        spawn = carla.Transform(
            carla.Location(x=tf.location.x + right.x * offset, y=tf.location.y + right.y * offset, z=tf.location.z),
            carla.Rotation(yaw=tf.rotation.yaw - 90.0),  # facing across the road, toward the left
        )
        self.key_actor = self._spawn("walker.pedestrian.0001", spawn, lift_m=1.0)
        self._cross_direction = carla.Vector3D(x=-right.x, y=-right.y, z=0.0)

    def tick(self, ego):
        if self.started:
            return
        distance = self.key_actor_distance(ego)
        if distance is not None and distance <= self.trigger_distance_m:
            self.key_actor.apply_control(carla.WalkerControl(direction=self._cross_direction, speed=self.walk_speed))
            self.started = True