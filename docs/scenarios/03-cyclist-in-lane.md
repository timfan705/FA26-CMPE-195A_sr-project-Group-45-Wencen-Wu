\# Scenario 03: Cyclist in Lane



\## Purpose

Verify the ego vehicle detects a slower cyclist ahead and slows down to follow at a safe distance instead of driving at full speed.



\## Setup

\- \*\*Map:\*\* Town03, single-lane road (spawn points TBD)

\- \*\*Weather:\*\* ClearNoon

\- \*\*Ego vehicle:\*\* Target speed 30 km/h (8.3 m/s)

\- \*\*Actor:\*\* 1 cyclist, 40 m ahead in the ego lane

\- \*\*Actor behavior:\*\* Rides straight in the same direction at 4 m/s (≈ 15 km/h)



\## Expected Behavior

1\. Detect cyclist (class `bicycle`) within 30 m

2\. Decision layer outputs `BRAKE`, then `FOLLOW`

3\. Ego matches cyclist speed and holds a following gap of about 8 m (2 s time gap)

4\. Ego does not attempt to pass (single lane)



\## Pass Criteria

\- No collision

\- Minimum gap to cyclist ≥ 5 m

\- Following gap stays within 8 m ± 3 m for 15 s

\- Passes 9 of 10 runs



\## Variations (later)

\- Cyclist swerves or slows suddenly

\- Two-lane road where ego passes with ≥ 1.5 m lateral clearance

\- Cyclist enters the lane from a bike lane

