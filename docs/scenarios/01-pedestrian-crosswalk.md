# Scenario 01: Pedestrian Crosswalk

## Purpose
Verify the ego vehicle detects a pedestrian entering a crosswalk and comes to a full stop with safe clearance.

## Setup
- **Map:** Town10HD_Opt, spawn point 69 (x=-28.6, y=140.5, heading +x), curb lane with 95 m of straight road
- **Map layers:** ParkedVehicles switched off. The parked cars on this street hide the waiting pedestrian until they step into the lane.
- **Weather:** ClearNoon
- **Ego vehicle:** Starts 50 m before the crosswalk, target speed 30 km/h (8.3 m/s)
- **Actor:** 1 pedestrian on the curb at the crosswalk
- **Trigger:** Pedestrian starts crossing when ego is 25 m from the crosswalk
- **Actor behavior:** Walks straight across at 1.4 m/s

## Expected Behavior
1. Detect pedestrian (class `person`) within 30 m
2. Decision layer outputs `STOP`
3. Ego comes to a full stop before the crosswalk
4. Ego waits until pedestrian has fully left the ego lane
5. Ego resumes to target speed

## Pass Criteria
- No collision
- Minimum distance to pedestrian ≥ 2 m
- Ego resumes within 5 s after pedestrian clears the lane
- Passes 9 of 10 runs

## Variations (later)
- Pedestrian stops in the middle of the crosswalk
- Pedestrian crosses outside a crosswalk (jaywalking)
- Night and rain weather
