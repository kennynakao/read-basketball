"""Causal, additional SportVU features for the READ next-action model.

Use only columns 0 (cutoff frame) and 1 (handler slot) of sample_game's rows.
Distances are in court feet, times in seconds, and signed longitudinal motion is
positive away from the inferred attacking basket. Control is inferred from
observed owner samples, and flight/bounce signals are trajectory measurements.
"""
import numpy as np


FEATURE_NAMES = (
    "ball_height", "ball_offset_x", "ball_offset_y", "ball_handler_distance",
    "ball_vx_160ms", "ball_vy_160ms", "ball_vz_160ms", "ball_speed_160ms",
    "ball_relative_vx_160ms", "ball_relative_vy_160ms", "ball_separation_rate_160ms",
    "ball_relative_speed_320ms", "ball_height_range_800ms", "ball_low_fraction_800ms",
    "ball_bounces_1200ms", "time_since_bounce", "ball_near_handler_fraction_800ms",
    "free_fast_ball_fraction_640ms", "ball_directness_320ms",
    "ball_best_teammate_alignment", "ball_best_forward_velocity_to_teammate",
    "guard1_vx_320ms", "guard1_vy_320ms", "guard1_speed_320ms",
    "guard1_closing_rate_320ms", "guard1_closing_rate_640ms",
    "guard2_vx_320ms", "guard2_vy_320ms", "guard2_closing_rate_320ms",
    "nearest_guard_min_distance_800ms", "nearest_guard_pressure_fraction_800ms",
    "nearest_guard_changed_640ms", "guard1_handler_relative_speed_320ms",
    "handler_ax_320ms", "handler_ay_320ms",
    "handler_control_age", "team_control_age", "time_since_handler_observed",
    "time_since_other_team_observed", "handler_owner_fraction_800ms",
    "teammate_owner_fraction_1600ms", "owner_unknown_fraction_800ms",
    "recent_teammate_to_handler_transfer",
    "shot_clock", "shot_clock_available", "shot_clock_countdown_rate_640ms",
    "time_since_shot_clock_reset", "game_clock", "quarter", "last_24s_of_period",
    "offense_mean_x", "offense_center_vx_640ms", "offense_vx_1100ms",
    "offense_retreat_fraction_640ms", "offense_advance_fraction_640ms",
    "offense_side_agreement", "history_seconds",
)
_MAX_AGE = 2.4
_BACK_STEPS = np.arange(72, -1, -1)
_LAGS = np.array([.16, .32, .64, 1.10])


def _norm(values):
    return np.linalg.norm(values, axis=-1)


def _fraction(condition, available):
    return np.sum(condition & available, axis=1) / np.maximum(available.sum(axis=1), 1)


def _age(age, condition):
    """Elapsed time since the newest marked observation, capped when unobserved."""
    return np.min(np.where(condition, age, _MAX_AGE), axis=1)


def _lags(g, cutoff, clock, segment):
    lookup = np.searchsorted(g.time, clock[:, None] - _LAGS, side="right") - 1
    safe = np.clip(lookup, 0, cutoff[:, None])
    elapsed = clock[:, None] - g.time[safe]
    valid = (lookup >= 0) & (g.segment[safe] == segment[:, None]) & (elapsed <= _LAGS + .18)
    return np.where(valid, safe, cutoff[:, None]), valid


def _motion(g, cut, handler, look, usable, off):
    sample = np.arange(len(cut))
    now = g.pos[cut]
    old = g.pos[look]
    now_player = now[sample, handler]
    old_player = old[sample[:, None], np.arange(len(_LAGS)), handler[:, None]]
    elapsed = np.maximum(g.time[cut, None] - g.time[look], .04)
    offensive_count = off.sum(axis=1).clip(1)
    team_center = np.where(off, now[:, :, 0], 0).sum(axis=1) / offensive_count
    past_center = np.where(off[:, None, :], old[:, :, :, 0], 0).sum(axis=2) / offensive_count[:, None]
    team_velocity = (team_center[:, None] - past_center) / elapsed
    # Near midcourt and with meaningful movement, use the trailing team trajectory
    # to resolve direction. A settled offense uses the occupied half.
    direction_from_motion = (abs(team_center - 47) <= 4) & usable[:, 3] & (abs(team_velocity[:, 3]) >= 2)
    attacks_right = np.where(direction_from_motion, team_velocity[:, 3] > 0, team_center > 47)
    sign = np.column_stack((np.where(attacks_right, -1, 1), np.where(now_player[:, 1] > 25, -1, 1)))
    player_velocity = (now[:, None, :, :] - old) * sign[:, None, None, :] / elapsed[:, :, None, None]
    handler_velocity = player_velocity[sample[:, None], np.arange(len(_LAGS)), handler[:, None]]
    rim_x = np.where(attacks_right, 94 - team_center, team_center)
    side_votes = (past_center > 47) == attacks_right[:, None]
    agreement = _fraction(side_votes, usable)

    separation = _norm(now - now_player[:, None, :])
    guard_slots = np.argsort(np.where(off, np.inf, separation), axis=1, kind="stable")[:, :2]
    guards = player_velocity[sample[:, None, None], np.arange(len(_LAGS))[None, :, None], guard_slots[:, None, :]]
    guard_dist = separation[sample[:, None], guard_slots]
    old_guards = old[sample[:, None, None], np.arange(len(_LAGS))[None, :, None], guard_slots[:, None, :]]
    old_dist = _norm(old_guards - old_player[:, :, None, :])
    closing_rate = (old_dist - guard_dist[:, None, :]) / elapsed[:, :, None]
    closest_before = np.argmin(np.where(
        off, np.inf, _norm(old[:, 2] - old_player[:, 2, None, :])
    ), axis=1)
    relative = guards[:, 1, 0] - handler_velocity[:, 1]
    speed_change = (
        handler_velocity[:, 0] - handler_velocity[:, 1]
    ) / np.maximum(elapsed[:, 1] - elapsed[:, 0], .08)[:, None]
    speed_change = np.where((usable[:, 0] & usable[:, 1])[:, None], speed_change, 0)
    team_run = player_velocity[:, 2, :, 0]
    extras = (
        guards[:, 1, 0, 0], guards[:, 1, 0, 1], _norm(guards[:, 1, 0]),
        closing_rate[:, 1, 0], closing_rate[:, 2, 0],
        guards[:, 1, 1, 0], guards[:, 1, 1, 1], closing_rate[:, 1, 1],
        usable[:, 2] & (closest_before != guard_slots[:, 0]), _norm(relative),
        speed_change[:, 0], speed_change[:, 1],
        rim_x, team_velocity[:, 2] * sign[:, 0], team_velocity[:, 3] * sign[:, 0],
        ((team_run > 2) & off).sum(axis=1) / offensive_count,
        ((team_run < -2) & off).sum(axis=1) / offensive_count,
        agreement,
    )
    return extras, now_player, old_player, sign, elapsed


def _history(g, cut, handler, clock, segment, off):
    trail = np.maximum(cut[:, None] - _BACK_STEPS, 0)
    raw_age = clock[:, None] - g.time[trail]
    valid = (
        (cut[:, None] >= _BACK_STEPS) & (g.segment[trail] == segment[:, None])
        & (raw_age <= _MAX_AGE)
    )
    owner_team = g.team[cut, handler]
    raw_owner = g.owner[trail]
    team = g.team[trail, np.maximum(raw_owner, 0)]
    controlled = raw_owner >= 0
    self_control = raw_owner == handler[:, None]
    same_team = controlled & (team == owner_team[:, None])
    other_team = controlled & ~same_team
    recent_other = _age(raw_age, valid & controlled & ~self_control)
    recent_rival = _age(raw_age, valid & other_team)
    # Start after the latest contradictory observed possession. Gaps with
    # ambiguous ownership do not create a new owner or fabricate a touch.
    self_run = valid & self_control & (raw_age < recent_other[:, None])
    team_run = valid & same_team & (raw_age < recent_rival[:, None])
    control_age = np.max(np.where(self_run, raw_age, 0), axis=1)
    team_age = np.max(np.where(team_run, raw_age, 0), axis=1)
    history = np.max(np.where(valid, raw_age, 0), axis=1)
    in_800ms = valid & (raw_age <= .80)
    newest_self = _age(raw_age, valid & self_control)
    newest_mate = _age(raw_age, valid & same_team & ~self_control)
    transfer = (newest_self < newest_mate) & (newest_mate < recent_rival) & ((newest_mate - newest_self) <= .8)

    player = g.pos[trail, handler[:, None]]
    ball = g.ball[trail]
    ball_dist = _norm(ball[:, :, :2] - player)
    # Direct distance to defenders, using only player slots of the lineup at cutoff.
    pressure = np.min(np.where(off[:, None, :], np.inf, _norm(
        g.pos[trail] - player[:, :, None, :]
    )), axis=2)
    min_pressure = np.min(np.where(in_800ms, pressure, np.inf), axis=1)
    delta = np.diff(g.time[trail], axis=1)
    step_ok = valid[:, 1:] & valid[:, :-1] & (delta > 0) & (delta <= .12)
    ball_delta = np.diff(ball, axis=1)
    step_speed = _norm(ball_delta[:, :, :2]) / np.maximum(delta, .01)
    recent_steps = step_ok & (raw_age[:, 1:] <= .64)
    free = ~controlled[:, :-1] & ~controlled[:, 1:]
    fast_free = free & (step_speed >= 18) & (ball[:, 1:, 2] < 10)
    local_distance = _norm(ball_delta[:, :, :2])
    path_length = np.sum(np.where(step_ok & (raw_age[:, 1:] <= .32), local_distance, 0), axis=1)

    height = ball[:, :, 2]
    bounce = (
        step_ok[:, :-1] & step_ok[:, 1:] & (height[:, 1:-1] <= 2.45)
        & (ball_delta[:, :-1, 2] < -.14) & (ball_delta[:, 1:, 2] > .14)
        & (ball_dist[:, 1:-1] <= 4.2)
    )
    bounce_count = np.sum(bounce & (raw_age[:, 1:-1] <= 1.20), axis=1)
    bounce_age = _age(raw_age[:, 1:-1], bounce)
    height_range = (
        np.max(np.where(in_800ms, height, -np.inf), axis=1)
        - np.min(np.where(in_800ms, height, np.inf), axis=1)
    )

    shot_clock = g.shot_clock[trail]
    active = np.isfinite(shot_clock) & (shot_clock >= 0) & (shot_clock <= 24.4)
    resets = np.diff(shot_clock, axis=1) > 2
    reset_age = _age(raw_age[:, 1:], resets & active[:, 1:] & active[:, :-1] & step_ok)
    extras = (
        height_range, _fraction(height <= 2.45, in_800ms), bounce_count, bounce_age,
        _fraction(ball_dist <= 3.1, in_800ms), _fraction(fast_free, recent_steps),
        min_pressure, _fraction(pressure <= 4, in_800ms),
        control_age, team_age, newest_self, recent_rival,
        _fraction(self_control, in_800ms),
        _fraction(same_team & ~self_control, valid & (raw_age <= 1.60)),
        _fraction(~controlled, in_800ms), transfer, reset_age, history,
    )
    return extras, path_length


def _batch(g, cutoff, handler):
    cutoff_time = g.time[cutoff]
    current_segment = g.segment[cutoff]
    off = g.team[cutoff] == g.team[cutoff, handler, None]
    look, usable = _lags(g, cutoff, cutoff_time, current_segment)
    motion, player, past_player, signed_axis, elapsed = _motion(g, cutoff, handler, look, usable, off)
    history, path_length = _history(g, cutoff, handler, cutoff_time, current_segment, off)

    ball = g.ball[cutoff]
    previous_ball = g.ball[look]
    delta = ball[:, None, :] - previous_ball
    velocity = delta / elapsed[:, :, None]
    relative = ball[:, :2] - player
    past_relative = previous_ball[:, :, :2] - past_player
    relative_velocity = (relative[:, None, :] - past_relative) / elapsed[:, :, None]
    separation = _norm(relative)
    direction = g.pos[cutoff] - ball[:, None, :2]
    teammate = off & (np.arange(off.shape[1])[None, :] != handler[:, None])
    distances = _norm(direction)
    unit = direction / np.maximum(distances[:, :, None], .3)
    toward = np.sum(unit * velocity[:, :1, :2], axis=2)
    best_toward = np.max(np.where(teammate, toward, -np.inf), axis=1)
    ball_speed = _norm(velocity[:, 0, :2])
    directness = _norm(delta[:, 1, :2]) / np.maximum(path_length, .3)

    current_clock = g.shot_clock[cutoff]
    past_clock = g.shot_clock[look[:, 2]]
    clock_known = np.isfinite(current_clock) & (current_clock >= 0) & (current_clock <= 24.4)
    clock_pair_ok = clock_known & usable[:, 2] & np.isfinite(past_clock) & (past_clock >= 0) & (past_clock <= 24.4)
    with np.errstate(invalid="ignore"):
        decay = np.where(clock_pair_ok, (past_clock - current_clock) / elapsed[:, 2], 0)
    relative_xy = relative * signed_axis
    quick_ball_xy = velocity[:, 0, :2] * signed_axis
    quick_relative = relative_velocity[:, 0] * signed_axis
    game_clock = np.nan_to_num(g.clock[cutoff], nan=0, posinf=0, neginf=0)

    extra = np.column_stack((
        ball[:, 2], relative_xy[:, 0], relative_xy[:, 1], separation,
        quick_ball_xy[:, 0], quick_ball_xy[:, 1], velocity[:, 0, 2], ball_speed,
        quick_relative[:, 0], quick_relative[:, 1], (separation - _norm(past_relative[:, 0])) / elapsed[:, 0],
        _norm(relative_velocity[:, 1]), *history[:6], np.clip(directness, 0, 1),
        best_toward / np.maximum(ball_speed, .4), best_toward,
        *motion[:8], *history[6:8], *motion[8:12], *history[8:16],
        np.where(clock_known, current_clock, 0), clock_known, np.clip(decay, -8, 4), history[16],
        game_clock, g.quarter[cutoff], game_clock <= 24,
        *motion[12:], history[17],
    ))
    return extra.astype(np.float32)


def augment(g, rows):
    """Return additional float32 features, one row per supplied sample.

    A lookback is limited to the same tracking segment, 2.4 elapsed seconds and
    the most recent 72 source frames. Missing older trajectory samples yield
    zero motion. Control and shot-clock-reset ages use 2.4 s when unobserved.
    """
    rows = np.asarray(rows)
    if rows.ndim != 2 or rows.shape[1] != 4 or rows.dtype.kind not in "iu":
        raise ValueError("Expected an integer N×4 array from sample_game.")
    if not len(rows):
        return np.empty((0, len(FEATURE_NAMES)), dtype=np.float32)
    cut, handler = rows[:, 0], rows[:, 1]
    if np.any((cut < 0) | (cut >= len(g.time)) | (handler < 0) | (handler >= g.pos.shape[1])):
        raise ValueError("Sample has an invalid cutoff frame or handler slot.")
    output = np.empty((len(rows), len(FEATURE_NAMES)), dtype=np.float32)
    for start in range(0, len(rows), 2048):
        stop = start + 2048
        output[start:stop] = _batch(g, cut[start:stop], handler[start:stop])
    return output
