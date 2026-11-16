from perception.adjacent_lane import in_left_lane_window

LANE = 3.5
EGO = (0.0, 0.0)
FACING_X = dict(forward=(1.0, 0.0), right=(0.0, 1.0))   # ego facing +x, left is -y


def check(other, ahead=30.0, behind=15.0, **facing):
    facing = facing or FACING_X
    return in_left_lane_window(EGO, facing["forward"], facing["right"], other, LANE, ahead, behind)


def test_car_ahead_in_left_lane():
    assert check((10.0, -3.5))


def test_car_beside_in_left_lane():
    assert check((0.0, -3.5))


def test_car_behind_in_left_lane_within_window():
    assert check((-10.0, -3.5))


def test_car_far_behind_ignored():
    assert not check((-20.0, -3.5))


def test_car_far_ahead_ignored():
    assert not check((40.0, -3.5))


def test_car_in_own_lane_ignored():
    assert not check((10.0, 0.0))


def test_car_in_right_lane_ignored():
    assert not check((10.0, 3.5))


def test_works_when_ego_rotated():
    # ego facing +y: forward (0, 1), right (-1, 0), so left lane is +x
    facing_y = dict(forward=(0.0, 1.0), right=(-1.0, 0.0))
    assert check((3.5, 10.0), **facing_y)
    assert not check((-3.5, 10.0), **facing_y)