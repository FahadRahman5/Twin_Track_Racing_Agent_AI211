"""Replays the AI's own recent key presses so it can act on a delayed screen."""
from collections import deque
from dataclasses import replace

from ..engine.constants import LANES, SPEED_DIVS, TIMER_DIV


class KeyPressMemory:
    """Log of the AI's own key presses."""
    def __init__(self, maxlen=32):
        self.log = deque(maxlen=maxlen)     # (mclk, steer, dspeed)

    def record(self, mclk, steer, dspeed):
        """Remember a press sent at tick mclk."""
        if self.log and self.log[-1][0] == mclk:
            self.log[-1] = (mclk, steer, dspeed)
        else:
            self.log.append((mclk, steer, dspeed))

    def project(self, obs, now):
        """Replay the presses since obs was taken to estimate the car's current state."""
        if now is None or now <= obs.mclk:
            return obs
        pending = {m: (s, d) for m, s, d in self.log if m >= obs.mclk}
        c = obs.rules.steer_cooldown
        lane, speed = obs.me.lane, obs.me.speed
        cd = obs.me.steer_cd
        steps, last_step = 0, obs.me.last_step_mclk
        for m in range(obs.mclk, now):
            s, d = pending.get(m, (0, 0))
            if s and cd == 0 and 0 <= lane + s < LANES:
                lane += s
                cd = c
            if d:
                speed = min(3, max(0, speed + d))
            if (m + 1) % SPEED_DIVS[speed] == 0:
                steps += 1
                last_step = m + 1
            if cd:
                cd -= 1
        rows = obs.me.rows
        if steps:
            rows = (None,) * min(steps, len(rows)) + rows[: max(0, len(rows) - steps)]
        me = replace(obs.me, rows=rows, lane=lane, speed=speed, steer_cd=cd,
                     road_steps=obs.me.road_steps + steps, last_step_mclk=last_step)
        return replace(obs, me=me, mclk=now, timer=now // TIMER_DIV)
