"""Original exact slew-limited first-order motor law, radians and seconds."""
import math


def advance(angle, omega, command, tau, acceleration, time):
    """Integrate dω/dt = clip((command-ω)/tau, -acceleration, acceleration).

    Signed angular velocities are supported for the recorded FLU spin axes.
    The command is constant over this interval; angles remain unwrapped.
    """
    if not all(math.isfinite(v) for v in (angle, omega, command, tau, acceleration, time)) or tau <= 0 or acceleration <= 0 or time < 0:
        raise ValueError('Invalid motor interval')
    delta = command-omega
    sign = 1. if delta >= 0 else -1.
    switch = max(0., (abs(delta)-acceleration*tau)/acceleration)
    linear = min(time, switch)
    result_angle = angle+omega*linear+.5*sign*acceleration*linear**2
    result_omega = omega+sign*acceleration*linear
    rest = time-linear
    if rest > 0:
        amplitude = command-result_omega
        # expm1 retains precision for tiny shutter offsets and equilibrium.
        decay_integral = -math.expm1(-rest/tau)
        result_angle += command*rest-amplitude*tau*decay_integral
        result_omega += amplitude*decay_integral
    return result_angle, result_omega
