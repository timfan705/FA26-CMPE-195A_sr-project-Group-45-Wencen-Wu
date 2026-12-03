# Scenario 03: Cyclist in Lane

## Purpose
Verify the ego vehicle detects a slower cyclist ahead and slows down to follow at a safe distance instead of driving at full speed.

## Setup
- **Map:** Town03_Opt, spawn point 46 (x=22.5, y=207.5, heading +x), 140 m of straight road. This road has a second lane, but the cyclist rule never outputs `AVOID`, so the ego does not pass.
- **Run length:** 24 s. At 4 m/s the cyclist reaches the end of the straight at 25 s, so the following phase is about 13 s, short of the 15 s in the pass criteria below. A longer straight is needed to test that criterion.
- **Weather:** ClearNoon
- **Ego vehicle:** Target speed 30 km/h (8.3 m/s)
- **Actor:** 1 cyclist, 40 m ahead in the ego lane
- **Actor behavior:** Rides straight in the same direction at 4 m/s (≈ 15 km/h)

## Expected Behavior
1. Detect cyclist (class `bicycle`) within 30 m
2. Decision layer outputs `BRAKE`, then `FOLLOW`
3. Ego matches cyclist speed and holds a following gap of about 8 m (2 s time gap)
4. Ego does not attempt to pass (single lane)

## Pass Criteria
- No collision
- Minimum gap to cyclist ≥ 5 m
- Following gap stays within 8 m ± 3 m for 15 s
- Passes 9 of 10 runs

## Variations (later)
- Cyclist swerves or slows suddenly
- Two-lane road where ego passes with ≥ 1.5 m lateral clearance
- Cyclist enters the lane from a bike lane
