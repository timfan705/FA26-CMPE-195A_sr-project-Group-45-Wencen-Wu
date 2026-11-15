\# Scenario 02: Stopped Car Ahead



\## Purpose

Verify the ego vehicle detects a stationary vehicle blocking its lane and either changes lanes safely or stops behind it.



\## Setup

\- \*\*Map:\*\* Town03, straight road with 2 lanes in the same direction (spawn points TBD)

\- \*\*Weather:\*\* ClearNoon

\- \*\*Ego vehicle:\*\* Starts in the right lane, target speed 30 km/h (8.3 m/s)

\- \*\*Actor:\*\* 1 parked vehicle, 60 m ahead in the ego lane, speed 0



\## Expected Behavior

1\. Detect vehicle (class `car`) within 30 m, estimated speed ≈ 0

2\. Decision layer outputs `BRAKE`

3\. If the adjacent lane is clear: output `AVOID`, change lanes, pass, continue

4\. If the adjacent lane is occupied: come to a stop behind the vehicle



\## Pass Criteria

\- No collision

\- If stopping: gap to stopped vehicle ≥ 5 m

\- If changing lanes: no lane invasion other than the intended lane change

\- Passes 9 of 10 runs



\## Variations (later)

\- \*\*02b:\*\* Adjacent lane occupied by moving traffic, so ego must stop

\- Stopped vehicle partially blocking the lane

\- Stopped vehicle around a curve (shorter detection time)

