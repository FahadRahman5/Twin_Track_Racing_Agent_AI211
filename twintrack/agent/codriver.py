"""Co-driver: rule base (forward chaining) + expectiminimax to pick speed and attacks."""
from ..engine.constants import TIMER_TICKS
from ..logic.kb import HornKB
from .adversarial import SState, StrategicSearch, WinModel

Q_ACTIONS = [(d, f) for f in (False, True) for d in (-1, 0, 1)]


def codriver_kb() -> HornKB:
    """Horn rules for firing and slowing down."""
    kb = HornKB()
    kb.tell(["HasCharge", "AttackReady"], "CanFire")
    kb.tell(["CanFire", "OppFast"], "FireWorth")
    kb.tell(["CanFire", "OppLowLives"], "FireWorth")
    kb.tell(["CanFire", "Behind", "LateGame"], "FireWorth")
    kb.tell(["CanFire", "ChargesFull"], "FireWorth")
    kb.tell(["TrapAhead", "Fast"], "SlowDown")
    kb.tell(["LastLife", "Ahead", "Fast"], "SlowDown")
    return kb


_KB = codriver_kb()


def kb_facts(obs, bb):
    """Facts about the current situation for the rule base."""
    me, op = obs.me, obs.opp
    f = []
    if me.charges > 0:
        f.append("HasCharge")
    if me.attack_ready:
        f.append("AttackReady")
    if op.speed >= 2:
        f.append("OppFast")
    if op.lives == 1:
        f.append("OppLowLives")
    if me.score < op.score - 10:
        f.append("Behind")
    if me.score > op.score + 10:
        f.append("Ahead")
    if obs.timer >= 80:
        f.append("LateGame")
    if obs.rules.max_charges and me.charges >= obs.rules.max_charges:
        f.append("ChargesFull")
    if bb.trap_ahead:
        f.append("TrapAhead")
    if me.speed >= 2:
        f.append("Fast")
    if me.lives == 1:
        f.append("LastLife")
    return f


def q_state(obs, bb):
    """Discretised state for the Q-table."""
    me, op = obs.me, obs.opp
    tl = TIMER_TICKS - obs.timer
    tb = 0 if tl > 84 else 1 if tl > 56 else 2 if tl > 28 else 3
    gap = me.score - op.score
    gb = 0 if gap < -40 else 1 if gap < -10 else 2 if gap <= 10 else 3 if gap <= 40 else 4
    return (me.lives, op.lives, tb, gb, me.speed, int(bb.trap_ahead), int(me.attack_ready))


class CoDriver:
    """Chooses speed and attacks once per timer tick."""
    def __init__(self, cfg, opp_model, bb, win_lr=None, my_hazard=None, qtable=None):
        self.cfg, self.opp, self.bb = cfg, opp_model, bb
        self.wm = WinModel(win_lr if cfg.use_win_model else None, cfg.aggression)
        self.my_hazard = my_hazard
        self.qtable = qtable
        self.last_timer = -1
        self.target = 0
        self.fire_now = False

    def _state(self, obs):
        me, op = obs.me, obs.opp
        return SState(me.score, op.score, me.lives, op.lives, me.speed, op.speed,
                      TIMER_TICKS - obs.timer, me.charges, me.attack_ready)

    def decide(self, obs):
        """Run the rules and the chosen controller; set the target speed."""
        cfg = self.cfg
        facts = _KB.forward_chain(kb_facts(obs, self.bb)) if cfg.use_kb else set()
        can_fire = obs.rules.attacks and obs.me.attack_ready
        fire_ok = can_fire and (("FireWorth" in facts) if cfg.use_kb else True)
        d, fire = 0, False
        if cfg.codriver == "fixed":
            self.target = cfg.fixed_speed
            fire = can_fire
        elif cfg.codriver == "qlearn" and self.qtable is not None:
            a = self.qtable.act(q_state(obs, self.bb), explore=False)
            d, fire = Q_ACTIONS[a]
            fire = fire and can_fire
        else:
            search = StrategicSearch(self.wm, self.opp, self.my_hazard, cfg.risk_scale,
                                     cfg.attack_effect, self.bb.trap_ahead)
            s = self._state(obs)
            if cfg.codriver == "minimax":
                v, a = search.minimax(s, cfg.search_depth, fire_ok=fire_ok)
            else:
                v, a = search.expectimax(s, cfg.search_depth, fire_ok=fire_ok)
            d, fire = a if a else (0, False)
            self.bb.p_win = v
            self.bb.last_codriver = {"value": round(v, 3), "dspeed": d, "fire": fire, "nodes": search.nodes}
        if cfg.codriver != "fixed":
            self.target = min(3, max(0, obs.me.speed + d))
        if "SlowDown" in facts:
            self.target = min(self.target, max(0, obs.me.speed - 1))
        self.fire_now = bool(fire and can_fire)
        self.bb.target_speed = self.target

    def act(self, obs):
        """Press W/S towards the target speed; fire if decided."""
        if obs.timer != self.last_timer or (self.bb.trap_ahead and obs.me.speed > 1):
            self.last_timer = obs.timer
            self.decide(obs)
        ds = 0
        if self.target > obs.me.speed:
            ds = 1
        elif self.target < obs.me.speed:
            ds = -1
        fire = self.fire_now
        self.fire_now = False
        return ds, fire
