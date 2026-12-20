"""Pygame client: menu, race screen and the AI X-ray.

Run with: python -m twintrack.play / OR / source .venv/bin/activate
                                          python -m twintrack.play
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass

if __name__ == "__main__" and not __package__:
    # allow running the file directly: re-run as a module so relative imports work
    import runpy
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
    runpy.run_module("twintrack.play", run_name="__main__")
    sys.exit()

import numpy as np
import pygame

from ..agent.config import AgentConfig
from ..agent.governor import Governor
from ..agent.hybrid import HybridAgent
from ..agent.models import RAW, ModelBundle, current_config_path, version_paths
from ..data.logger import MatchLogger
from ..engine import Action, Game, observe
from ..engine.constants import (FSM_IDLE, FSM_OVER, FSM_RACE, LANES, MCLK_HZ, ROWS, SPEED_DIVS,
                                TIMER_TICKS, WARN_FROM)
from ..engine.rules import ARENA, CLASSIC

W, H = 1180, 740
CELL = 48
ROAD_W, ROAD_H = CELL * LANES, CELL * ROWS
PAD = 24                                  # card padding around a road
CARD_W = ROAD_W + 2 * PAD
CARD_Y = 112
HEAD_H = 88
FOOT_H = 96
CARD_H = HEAD_H + ROAD_H + FOOT_H
ROAD_Y = CARD_Y + HEAD_H
LEFT_X = 40 + PAD
RIGHT_X = W - 40 - PAD - ROAD_W

FONT_DIR = os.path.join(os.path.dirname(__file__), "fonts")
_SANS_FALLBACK = "helveticaneue,helvetica,arial"
_MONO_FALLBACK = "sfnsmono,menlo,consolas,monospace"
FONTS = {
    "display": ("SpaceGrotesk-Bold.ttf", _SANS_FALLBACK, True),
    "sans": ("IBMPlexSans-Regular.ttf", _SANS_FALLBACK, False),
    "sans_md": ("IBMPlexSans-Medium.ttf", _SANS_FALLBACK, False),
    "mono": ("IBMPlexMono-Regular.ttf", _MONO_FALLBACK, False),
    "mono_md": ("IBMPlexMono-Medium.ttf", _MONO_FALLBACK, False),
    "mono_sb": ("IBMPlexMono-SemiBold.ttf", _MONO_FALLBACK, True),
}

# 5x7 dot-matrix glyphs, only the letters the logo and "VS" marks need.
GLYPHS = {
    "A": (".###.", "#...#", "#...#", "#####", "#...#", "#...#", "#...#"),
    "C": (".###.", "#...#", "#....", "#....", "#....", "#...#", ".###."),
    "I": ("#####", "..#..", "..#..", "..#..", "..#..", "..#..", "#####"),
    "K": ("#...#", "#..#.", "#.#..", "##...", "#.#..", "#..#.", "#...#"),
    "N": ("#...#", "##..#", "##..#", "#.#.#", "#..##", "#..##", "#...#"),
    "R": ("####.", "#...#", "#...#", "####.", "#.#..", "#..#.", "#...#"),
    "S": (".####", "#....", "#....", ".###.", "....#", "....#", "####."),
    "T": ("#####", "..#..", "..#..", "..#..", "..#..", "..#..", "..#.."),
    "V": ("#...#", "#...#", "#...#", "#...#", "#...#", ".#.#.", "..#.."),
    "W": ("#...#", "#...#", "#...#", "#.#.#", "#.#.#", "##.##", "#...#"),
    " ": (".....",) * 7,
}

S = 1.0                                   # pixels per logical point; set by App._init_display


def P(v):
    """Logical points -> physical pixels."""
    return int(round(v * S))


def load_font(role, size):
    """Bundled font, or a system font as fallback."""
    file, fallback, bold = FONTS[role]
    try:
        return pygame.font.Font(os.path.join(FONT_DIR, file), P(size))
    except OSError:
        return pygame.font.SysFont(fallback, P(size), bold=bold)


Color = tuple


@dataclass(frozen=True)
class Theme:
    """Colour palette."""
    name: str
    BG: Color                   # the void: page, cards, boards
    SURFACE: Color              # raised areas: focused menu row, modal, x-ray panel
    FG: Color                   # primary text, the AI car, active controls
    FG2: Color                  # secondary text
    FG3: Color                  # tertiary: micro-labels, coordinates, legends
    BORDER: Color               # 1px structure lines
    BORDER_HI: Color            # board frames, focused borders, empty indicator cells
    GRID: Color                 # minor grid lines
    GRID_MAJOR: Color           # axes and intersection ticks
    ACCENT: Color               # the one red: obstacles, live state, warnings


DARK = Theme(
    name="dark",
    BG=(10, 10, 10), SURFACE=(23, 23, 23),
    FG=(245, 245, 245), FG2=(153, 153, 153), FG3=(112, 112, 112),
    BORDER=(48, 48, 48), BORDER_HI=(84, 84, 84), GRID=(28, 28, 28), GRID_MAJOR=(52, 52, 52),
    ACCENT=(255, 48, 48),
)

_rr_cache: dict = {}


def rrect_surf(w, h, r, color):
    """Anti-aliased rounded rect (supersampled, cached). Sizes in pixels; color RGB or RGBA."""
    w, h = max(1, int(w)), max(1, int(h))
    r = min(int(r), w // 2, h // 2)
    key = (w, h, r, tuple(color))
    s = _rr_cache.get(key)
    if s is None:
        k = 3
        rgba = tuple(color) if len(color) == 4 else (*color, 255)
        big = pygame.Surface((w * k, h * k), pygame.SRCALPHA)
        big.fill((*rgba[:3], 0))
        pygame.draw.rect(big, rgba, big.get_rect(), border_radius=r * k)
        s = pygame.transform.smoothscale(big, (w, h))
        _rr_cache[key] = s
    return s


def tone(freq, ms, vol=0.25):
    """A sine beep as a pygame Sound (None if audio is unavailable)."""
    try:
        sr = 22050
        t = np.arange(int(sr * ms / 1000)) / sr
        wave = (np.sin(2 * np.pi * freq * t) * 32767 * vol).astype(np.int16)
        fade = np.minimum(1, np.minimum(t, t[-1] - t) * 200)
        wave = (wave * fade).astype(np.int16)
        return pygame.sndarray.make_sound(np.column_stack([wave, wave]))
    except Exception:
        return None


class Sounds:
    """Game sound effects."""
    def __init__(self):
        ok = True
        try:
            pygame.mixer.init(22050, -16, 2, 512)
        except Exception:
            ok = False
        self.beep = tone(880, 90) if ok else None
        self.hit = tone(160, 220, 0.35) if ok else None
        self.coin = tone(1320, 70) if ok else None
        self.win = tone(660, 400) if ok else None
        self.fire = tone(420, 120) if ok else None

    def play(self, name):
        s = getattr(self, name, None)
        if s:
            s.play()


class Menu:
    """Menu state and keys."""
    ITEMS = ["mode", "players", "difficulty", "ai", "name", "start"]

    def __init__(self):
        self.i = 0
        self.mode = 1
        self.players = 1          # 0 solo, 1 duo
        self.difficulty = 0
        self.versions = ["current"] + list(version_paths())
        self.ai = 0
        self.name = "player"
        self.editing = False

    @property
    def rules(self):
        return [CLASSIC, ARENA][self.mode]

    def handle(self, e):
        """Handle a key; returns 'start' to begin a race."""
        if self.editing:
            if e.key == pygame.K_RETURN:
                self.editing = False
            elif e.key == pygame.K_BACKSPACE:
                self.name = self.name[:-1]
            elif e.unicode and (e.unicode.isalnum() or e.unicode in "-_") and len(self.name) < 14:
                self.name += e.unicode
            return None
        k = e.key
        if k in (pygame.K_UP, pygame.K_w):
            self.i = (self.i - 1) % len(self.ITEMS)
        elif k in (pygame.K_DOWN, pygame.K_s):
            self.i = (self.i + 1) % len(self.ITEMS)
        elif k in (pygame.K_LEFT, pygame.K_RIGHT):
            d = 1 if k == pygame.K_RIGHT else -1
            item = self.ITEMS[self.i]
            if item == "mode":
                self.mode = (self.mode + d) % 2
            elif item == "players":
                self.players = (self.players + d) % 2
            elif item == "difficulty":
                self.difficulty = (self.difficulty + d) % 3
            elif item == "ai":
                self.ai = (self.ai + d) % len(self.versions)
        elif k == pygame.K_RETURN:
            item = self.ITEMS[self.i]
            if item == "name":
                self.editing = True
            else:
                return "start"
        return None


class App:
    """Game window: input, timing and drawing."""
    def __init__(self, scale=None):
        """Window, fonts, sounds and state."""
        pygame.init()
        self._init_display(scale)
        self.clock = pygame.time.Clock()
        f = load_font
        self.f_display = f("display", 64)
        self.f_head = f("display", 34)
        self.f_modal = f("display", 52)
        self.f_title = f("display", 24)
        self.f_btn = f("display", 20)
        self.f_brand = f("display", 15)
        self.f_body = f("sans", 15)
        self.f_small = f("sans", 13)
        self.f_score = f("mono_sb", 34)
        self.f_timer = f("mono_sb", 30)
        self.f_stat = f("mono_sb", 26)
        self.f_num = f("mono_md", 20)
        self.f_val = f("mono_md", 14)
        self.f_ctl = f("mono_md", 12)
        self.f_mono = f("mono", 12)
        self.f_label = f("mono_md", 10)
        self._caps: dict = {}
        self._fog: dict = {}
        self._hero: dict = {}
        self._dm: dict = {}
        self._trail = ([], [])         # recent (ms, x) of each car, for the lane-change ghost
        self._backdrop = None          # (key, frosted frame) behind the open modal
        self.sounds = Sounds()
        self.menu = Menu()
        self.state = "menu"
        self.xray = False
        self.models = ModelBundle()
        self.acc = 0.0                 # time since the last engine tick (s)
        self.frame_dt = 0.0
        self.car_x = [None, None]      # animated car x per team (logical px)

    def _init_display(self, scale):
        """Open a high-DPI window when possible and draw at its real pixel density."""
        global S
        self.renderer = self.texture = None
        if scale is not None:                       # explicit scale: offscreen (tests / screenshots)
            S = float(scale)
            self.screen = pygame.Surface((P(W), P(H)))
            return
        try:
            from pygame._sdl2.video import Renderer, Texture
            self.window = pygame.Window("Twin Track: Human vs Machine", (W, H), allow_high_dpi=True)
            self.renderer = Renderer(self.window, vsync=True)
            vw, vh = self.renderer.get_viewport().size
            S = vw / W
            self.screen = pygame.Surface((vw, vh))
            self.texture = Texture(self.renderer, (vw, vh), streaming=True)
            pygame.key.start_text_input()
        except Exception:
            S = 1.0
            self.renderer = self.texture = None
            pygame.display.set_caption("Twin Track: Human vs Machine")
            self.screen = pygame.display.set_mode((W, H))

    def present(self):
        """Show the finished frame."""
        if self.renderer is not None and self.texture is not None:
            self.texture.update(self.screen)
            self.renderer.clear()
            self.texture.draw()
            self.renderer.present()
        elif pygame.display.get_surface() is not None:   # offscreen App(scale=...) has no window
            pygame.display.flip()

    @property
    def t(self) -> Theme:
        return DARK

    def new_session(self):
        """Build the AI and a new game from the menu choices."""
        m = self.menu
        rules = m.rules
        ver = m.versions[m.ai]
        if ver == "current":
            p = current_config_path()
            cfg = AgentConfig.from_json(p) if os.path.exists(p) else AgentConfig()
            vf = os.path.join(os.path.dirname(p), "current_version.txt")
            self.ai_version = "v0"
            if os.path.exists(vf):
                with open(vf) as f:
                    self.ai_version = f.read().strip() or "v0"
        else:
            cfg = AgentConfig.from_json(version_paths()[ver])
            self.ai_version = ver
        mode = ["fair", "rookie", "unleashed"][m.difficulty]
        self.solo = m.players == 0
        self.difficulty = mode
        self.agent = HybridAgent(cfg, self.models)
        self.ai = Governor(self.agent, mode, solo=self.solo, seed=pygame.time.get_ticks())
        if self.models.human and self.models.human.get("reaction_ms") and mode != "unleashed":
            rt = self.models.human["reaction_ms"]
            self.ai = Governor.from_human_reaction(self.agent, rt, mode=mode, solo=self.solo,
                                                   seed=pygame.time.get_ticks())
        if not m.name.strip():
            m.name = "player"
        m.editing = False
        self.game = Game(rules, seed=pygame.time.get_ticks())
        self.state = "game"
        self.acc = 0.0
        self.car_x = [None, None]
        self.pending_steer = []
        self.pending_speed = 0
        self.pending_fire = False
        self.logger = None
        self.results = []

    def start_race(self):
        """Start the race and the match logger."""
        g = self.game
        g.press_start()                       # IDLE -> RACE
        self.ai.reset(0, g.rules, pygame.time.get_ticks())
        self.logger = MatchLogger(RAW, cohort="human", ai_version=self.ai_version, difficulty=self.difficulty,
                                  solo=self.solo, kinds=("ai", "human"), players=("ai", self.menu.name),
                                  styles=("", ""))
        self.logger.begin(g, (self.agent.name, self.menu.name), g.rng.randrange(10 ** 6))
        self.pending_steer.clear()

    def human_action(self):
        """Human action for this tick from the queued presses."""
        t = self.game.teams[1]
        steer = 0
        if self.pending_steer and t.steer_cd == 0:
            steer = self.pending_steer.pop(0)
        a = Action(steer, self.pending_speed, self.pending_fire)
        self.pending_speed, self.pending_fire = 0, False
        return a

    def on_key(self, e):
        """Keyboard input for the menu and the race."""
        if self.state == "menu":
            if self.menu.handle(e) == "start":
                self.new_session()
            return
        k = e.key
        g = self.game
        if k == pygame.K_ESCAPE:
            self.state = "menu"
            self.menu.versions = ["current"] + list(version_paths())
            return
        if k == pygame.K_x:
            self.xray = not self.xray
        if k == pygame.K_RETURN:
            if g.fsm == FSM_IDLE:
                self.start_race()
            elif g.fsm == FSM_OVER:
                g.press_start()               # OVER -> IDLE (press again to race)
            return
        if g.fsm != FSM_RACE:
            return
        if k == pygame.K_LEFT and len(self.pending_steer) < 2:
            self.pending_steer.append(-1)
        elif k == pygame.K_RIGHT and len(self.pending_steer) < 2:
            self.pending_steer.append(1)
        elif k == pygame.K_w:
            self.pending_speed = 1
        elif k == pygame.K_s:
            self.pending_speed = -1
        elif k == pygame.K_e:
            self.pending_fire = True

    def step(self):
        """Advance the engine by one master tick."""
        g = self.game
        if g.fsm != FSM_RACE:
            g.tick()
            return
        a_ai = self.ai.act(observe(g, 0))
        a_hu = self.human_action()
        g.tick((a_ai, a_hu))
        if self.logger:
            self.logger.tick(g, (a_ai, a_hu), (self.ai, None))
        for (_, team, kind, val) in g.events:
            if kind == "hit":
                self.sounds.play("hit")
            elif kind == "coin" and team == 1:
                self.sounds.play("coin")
            elif kind == "fire":
                self.sounds.play("fire")
        if g.mclk % 16 == 0 and g.timer >= WARN_FROM:
            self.sounds.play("beep")
        if g.over:
            if self.logger:
                self.logger.end(g, None)
            self.sounds.play("win")
            self.results.append(g.result)

    def run(self):
        # vsync already paces frames; the clock is only a cap
        """Main loop: input, fixed-rate engine ticks, drawing."""
        cap = 240 if self.renderer is not None else 60
        while True:
            dt = min(self.clock.tick(cap) / 1000, 0.25)   # clamp: a stalled frame must not fast-forward
            self.frame_dt = dt
            for e in pygame.event.get():
                if e.type in (pygame.QUIT, pygame.WINDOWCLOSE):
                    pygame.quit()
                    return
                if e.type == pygame.KEYDOWN:
                    self.on_key(e)
            if self.state == "game":
                self.acc += dt
                while self.acc >= 1 / MCLK_HZ:
                    self.step()
                    self.acc -= 1 / MCLK_HZ
            self.draw()
            self.present()

    def shown_lane(self, team):
        """The lane to draw. A queued human steer is applied at the very next tick, before any road
        step, so its outcome is already certain: show it now instead of up to 67 ms later."""
        t = self.game.teams[team]
        if team == 1 and self.game.fsm == FSM_RACE and self.pending_steer and t.steer_cd == 0:
            return min(LANES - 1, max(0, t.lane + self.pending_steer[0]))
        return t.lane

    def shown_speed(self, team):
        """Speed to draw, including a queued press."""
        t = self.game.teams[team]
        if team == 1 and self.game.fsm == FSM_RACE and self.pending_speed:
            return min(3, max(0, t.speed + self.pending_speed))
        return t.speed

    def scroll(self, team):
        """Fraction (0..1) of the way to this team's next road step, for smooth scrolling."""
        g = self.game
        if g.fsm != FSM_RACE:
            return 0.0
        t = g.teams[team]
        d = SPEED_DIVS[t.speed]
        nxt = (g.mclk // d + 1) * d
        prev = min(t.last_step_mclk, nxt - 1)
        now = g.mclk + self.acc * MCLK_HZ
        return min(0.999, max(0.0, (now - prev) / (nxt - prev)))

    # Every primitive takes logical coordinates and draws in physical pixels.
    @staticmethod
    def _logical(r):
        return pygame.Rect(r.x / S, r.y / S, r.w / S, r.h / S)

    @staticmethod
    def _phys(rect):
        x, y, w, h = rect
        return pygame.Rect(P(x), P(y), P(x + w) - P(x), P(y + h) - P(y))

    def text(self, s, font, col, pos, anchor="topleft", surf=None):
        """Draw text at logical coordinates."""
        img = font.render(str(s), True, col)
        r = img.get_rect(**{anchor: (P(pos[0]), P(pos[1]))})
        (surf or self.screen).blit(img, r)
        return self._logical(r)

    def tw(self, font, s):
        return font.size(s)[0] / S

    def caps_img(self, s, col, font=None, track=0.8):
        """Letter-spaced uppercase label, cached. Mono by default: the technical micro-type."""
        font = font or self.f_label
        key = (s, col, S, id(font), track)
        img = self._caps.get(key)
        if img is None:
            glyphs = [font.render(c, True, col) for c in s.upper()]
            tr = track * S
            w = int(sum(g.get_width() for g in glyphs) + tr * max(0, len(glyphs) - 1))
            img = pygame.Surface((max(1, w), font.get_height()), pygame.SRCALPHA)
            x = 0.0
            for g in glyphs:
                img.blit(g, (int(x), 0))
                x += g.get_width() + tr
            self._caps[key] = img
        return img

    def caps(self, s, col, pos, anchor="topleft", track=0.8, font=None, surf=None):
        """Draw a letter-spaced uppercase label."""
        img = self.caps_img(s, col, font, track)
        r = img.get_rect(**{anchor: (P(pos[0]), P(pos[1]))})
        (surf or self.screen).blit(img, r)
        return self._logical(r)

    def rr(self, rect, color, r, surf=None):
        pr = self._phys(rect)
        (surf or self.screen).blit(rrect_surf(pr.w, pr.h, P(r), color), pr.topleft)

    def fill(self, rect, color, r=0, surf=None):
        """Filled rectangle, rounded if r > 0."""
        if r or len(color) == 4:
            self.rr(rect, color, r, surf)
        else:
            pygame.draw.rect(surf or self.screen, color, self._phys(rect))

    def frame(self, rect, color, r=0, width=1, surf=None):
        """A precise outline. 1 logical point wide, so it is a 2px line on a Retina screen."""
        pygame.draw.rect(surf or self.screen, color, self._phys(rect), max(1, P(width)), border_radius=P(r))

    def dot(self, center, radius, color, surf=None):
        d = max(2, P(radius * 2))
        (surf or self.screen).blit(rrect_surf(d, d, d // 2, color),
                                   (P(center[0]) - d // 2, P(center[1]) - d // 2))

    def line(self, col, a, b, width=1, surf=None):
        pygame.draw.line(surf or self.screen, col, (P(a[0]), P(a[1])), (P(b[0]), P(b[1])), max(1, P(width)))

    def hair(self, col, a, b, surf=None):
        """A one-physical-pixel line, for the grid: finer than any border, so it never competes."""
        pygame.draw.line(surf or self.screen, col, (P(a[0]), P(a[1])), (P(b[0]), P(b[1])), 1)

    def dash(self, col, a, b, on=3, off=3, surf=None):
        """Dashed line."""
        (x0, y0), (x1, y1) = a, b
        n = max(abs(x1 - x0), abs(y1 - y0))
        if n <= 0:
            return
        ux, uy = (x1 - x0) / n, (y1 - y0) / n
        d = 0.0
        while d < n:
            e = min(n, d + on)
            self.line(col, (x0 + ux * d, y0 + uy * d), (x0 + ux * e, y0 + uy * e), 1, surf)
            d += on + off

    def corners(self, rect, col, arm=8, gap=4, surf=None):
        """L-shaped registration marks just outside a rectangle, like crop marks on a drawing."""
        x, y, w, h = rect
        for cx, sx in ((x - gap, 1), (x + w + gap, -1)):
            for cy, sy in ((y - gap, 1), (y + h + gap, -1)):
                self.line(col, (cx, cy), (cx + sx * arm, cy), 1, surf)
                self.line(col, (cx, cy), (cx, cy + sy * arm), 1, surf)

    def bracket(self, rect, col, arm=3, surf=None):
        """Square brackets around a key name."""
        x, y, w, h = rect
        for sx, d in ((x, 1), (x + w, -1)):
            self.line(col, (sx, y), (sx, y + h), 1, surf)
            self.line(col, (sx, y), (sx + d * arm, y), 1, surf)
            self.line(col, (sx, y + h), (sx + d * arm, y + h), 1, surf)

    def keycap(self, key, pos, col, anchor="midleft", surf=None):
        """A key name in a sharp bracket: [ ENTER ]."""
        rect = pygame.Rect(0, 0, int(self.tw(self.f_ctl, key) + 16), 18)
        setattr(rect, anchor, pos)
        self.bracket(rect, col, surf=surf)
        self.text(key, self.f_ctl, col, rect.center, "center", surf)
        return rect

    def legend(self, items, center, surf=None):
        """A row of [ KEY ] LABEL pairs, laid out like the key in a technical manual."""
        th = self.t
        parts = []
        for key, label in items:
            kw = self.tw(self.f_ctl, key) + 16
            lw = self.caps_img(label, th.FG2).get_width() / S
            parts.append((key, label, kw, lw))
        sep = 28
        total = sum(kw + 8 + lw for _, _, kw, lw in parts) + sep * (len(parts) - 1)
        x = center[0] - total / 2
        for i, (key, label, kw, lw) in enumerate(parts):
            self.keycap(key, (x, center[1]), th.FG2, surf=surf)
            self.caps(label, th.FG2, (x + kw + 8, center[1]), "midleft", surf=surf)
            x += kw + 8 + lw
            if i < len(parts) - 1:
                self.fill((round(x + sep / 2) - 1, round(center[1]) - 1, 3, 3), th.FG3, surf=surf)
                x += sep

    def dm_img(self, s, pitch, col):
        """Dot-matrix text image (cached)."""
        key = (s, pitch, col, S)
        img = self._dm.get(key)
        if img is None:
            cols = len(s) * 6 - 1
            img = pygame.Surface((max(1, P(cols * pitch)), max(1, P(7 * pitch))), pygame.SRCALPHA)
            rad = max(1, P(pitch * 0.36))
            for i, ch in enumerate(s.upper()):
                for ry, row in enumerate(GLYPHS.get(ch, GLYPHS[" "])):
                    for rx, bit in enumerate(row):
                        if bit == "#":
                            c = (P((i * 6 + rx + 0.5) * pitch), P((ry + 0.5) * pitch))
                            pygame.draw.circle(img, col, c, rad)
            self._dm[key] = img
        return img

    def dm(self, s, pos, pitch, col, anchor="center", surf=None):
        """Dot-matrix lettering. Kept for branding marks only, so it stays special."""
        img = self.dm_img(s, pitch, col)
        r = img.get_rect(**{anchor: (P(pos[0]), P(pos[1]))})
        (surf or self.screen).blit(img, r)
        return self._logical(r)

    def panel(self, rect, fill=None, edge=None, r=8, surf=None):
        """A card: a flat area with a 1px edge. Depth comes from edges and tone, never shadows."""
        th = self.t
        if fill is not None:
            self.fill(rect, fill, r, surf)
        self.frame(rect, edge or th.BORDER, r, surf=surf)

    def chip(self, label, pos, anchor="topright", col=None, edge=None):
        """Small outlined label."""
        th = self.t
        img = self.caps_img(label, col or th.FG2)
        rect = pygame.Rect(0, 0, int(img.get_width() / S + 16), 22)
        setattr(rect, anchor, pos)
        self.frame(rect, edge or th.BORDER_HI, 4)
        self.caps(label, col or th.FG2, rect.center, "center")
        return rect

    def logo(self, pos, size=32, surf=None):
        """Two dotted tracks on a solid tile, with one red dot for the car."""
        th = self.t
        r = pygame.Rect(pos, (size, size))
        self.fill(r, th.FG, 4, surf)
        pitch = size / 6
        for i in range(5):
            for k, gx in enumerate((2, 4)):
                col = th.ACCENT if (k, i) == (1, 3) else th.BG
                self.dot((r.x + gx * pitch, r.y + (i + 1) * pitch), pitch * 0.3, col, surf)
        return r

    def draw(self):
        """Draw the current screen."""
        th = self.t
        self.screen.fill(th.BG)
        if self.state == "menu":
            self.draw_menu()
        else:
            self.draw_game()

    def blink(self, period=1000):
        return (pygame.time.get_ticks() // (period // 2)) % 2 == 0

    def mini_board(self, s, x0, y0, c, human, lane, blocks, coin):
        """One small road for the menu's schematic: grid, fog line, obstacles, one car."""
        th = self.t
        n = 8
        size = c * n
        for i in range(1, n):
            col = th.GRID_MAJOR if i == n // 2 else th.GRID
            self.hair(col, (x0 + i * c, y0), (x0 + i * c, y0 + size), s)
            self.hair(col, (x0, y0 + i * c), (x0 + size, y0 + i * c), s)
        self.dash(th.BORDER_HI, (x0, y0 + 3 * c), (x0 + size, y0 + 3 * c), 2, 3, s)
        for gy in range(1, 3 * 2):
            for gx in range(1, n * 2):
                self.fill((x0 + gx * c / 2 - 0.5, y0 + gy * c / 2 - 0.5, 1, 1), th.GRID_MAJOR, surf=s)
        for (r, l) in blocks:
            self.fill((x0 + l * c + 3, y0 + r * c + 3, c - 6, c - 6), th.ACCENT, 1, s)
        cr, cl = coin
        pygame.draw.circle(s, th.FG, (P(x0 + cl * c + c / 2), P(y0 + cr * c + c / 2)), P(c / 2 - 5), max(1, P(1)))
        pill = pygame.Rect(0, 0, c * 0.5, c * 0.78)
        pill.center = (x0 + lane * c + c / 2, y0 + 7 * c + c / 2)
        self.fill(pill, th.FG, pill.w // 2, s)
        if human:
            self.fill(pill.inflate(-3, -3), th.BG, pill.w // 2 - 1, s)
            self.dot(pill.center, 1.5, th.FG, s)
        self.frame((x0, y0, size, size), th.BORDER_HI, surf=s)
        self.corners((x0, y0, size, size), th.FG, 6, 4, s)

    def hero_surface(self, hero: pygame.Rect) -> pygame.Surface:
        """The menu's left panel. Static, so it is drawn once and cached."""
        th = self.t
        s = self._hero.get(th.name)
        if s is not None:
            return s
        s = pygame.Surface(self.screen.get_size(), pygame.SRCALPHA)
        for gy in range(hero.y + 16, hero.bottom - 8, 16):
            for gx in range(hero.x + 16, hero.right - 8, 16):
                self.fill((gx - 0.5, gy - 0.5, 1, 1), th.GRID_MAJOR, surf=s)
        hx = hero.x + 24
        self.fill((hero.x + 1, hero.y + 1, hero.w - 2, 95), th.BG, surf=s)
        self.logo((hx, hero.y + 24), surf=s)
        self.caps("Twin Track", th.FG, (hx + 44, hero.y + 30), font=self.f_brand, track=1.5, surf=s)
        self.caps("Human vs Machine", th.FG3, (hx + 44, hero.y + 48), surf=s)
        for i, meta in enumerate(("AI211", "Engine DLD-01", "8 x 8 grid")):
            self.caps(meta, th.FG3, (hero.right - 24, hero.y + 24 + i * 15), "topright", surf=s)
        self.hair(th.BORDER, (hero.x, hero.y + 96), (hero.right - 1, hero.y + 96), s)

        c = 18
        size = c * 8
        gap = 96
        bx = hero.centerx - size - gap / 2
        by = hero.y + 152
        for i, (tag, human, lane, blocks, coin) in enumerate((
                ("L / Machine", False, 2, [(4, 5), (4, 6), (6, 0), (3, 3)], (5, 2)),
                ("R / Human", True, 5, [(5, 2), (5, 3), (3, 6), (6, 7)], (4, 4)))):
            x0 = bx + i * (size + gap)
            self.caps(tag, th.FG2, (x0, by - 26), surf=s)
            self.caps(f"0{i + 1}", th.FG3, (x0 + size, by - 26), "topright", surf=s)
            self.mini_board(s, x0, by, c, human, lane, blocks, coin)
            dy = by + size + 16
            self.hair(th.FG3, (x0, dy), (x0 + size, dy), s)
            for ex in (x0, x0 + size):
                self.hair(th.FG3, (ex, dy - 4), (ex, dy + 4), s)
            self.fill((x0 + size / 2 - 30, dy - 6, 60, 12), th.BG, surf=s)
            self.caps("8 lanes", th.FG3, (x0 + size / 2, dy), "center", surf=s)
        self.dm("VS", (hero.centerx, by + size / 2), 4, th.FG3, surf=s)

        ty = hero.y + 364
        self.text("HUMAN", self.f_display, th.FG, (hx - 3, ty), surf=s)
        self.text("VS MACHINE.", self.f_display, th.FG, (hx - 3, ty + 62), surf=s)
        for i, line in enumerate(("Two roads, one clock. Out-drive an AI",
                                  "that learns from every match you play.")):
            self.text(line, self.f_body, th.FG2, (hx, ty + 138 + i * 22), surf=s)

        strip_y = hero.bottom - 88
        self.hair(th.BORDER, (hero.x, strip_y), (hero.right - 1, strip_y), s)
        cw = hero.w / 3
        secs = round(TIMER_TICKS * 16 / MCLK_HZ)
        for i, (val, label) in enumerate(((f"{LANES:02d}", "Lanes / road"), ("02", "Roads / match"),
                                          (f"{secs // 60}:{secs % 60:02d}", "Clock / match"))):
            cx = hero.x + i * cw
            if i:
                self.hair(th.BORDER, (cx, strip_y), (cx, hero.bottom), s)
            self.text(val, self.f_stat, th.FG, (cx + 24, strip_y + 14), surf=s)
            self.caps(label, th.FG3, (cx + 24, strip_y + 56), surf=s)
        self._hero[th.name] = s
        return s

    def toggle(self, names, cur, right, cy, focused):
        """Segmented choice. The chosen option is a solid block; the others are outlines."""
        th = self.t
        x = right
        for j in reversed(range(len(names))):
            label = names[j]
            w = self.caps_img(label, th.FG).get_width() / S + 24
            rect = pygame.Rect(0, 0, int(w), 30)
            rect.midright = (x, cy)
            if j == cur:
                self.fill(rect, th.FG, 4)
                self.caps(label, th.BG, rect.center, "center")
            else:
                self.frame(rect, th.BORDER_HI if focused else th.BORDER, 4)
                self.caps(label, th.FG2 if focused else th.FG3, rect.center, "center")
            x = rect.left - 4

    def draw_menu(self):
        """Menu screen."""
        th = self.t
        m = self.menu
        hero = pygame.Rect(40, 40, 520, H - 88)
        self.screen.blit(self.hero_surface(hero), (0, 0))
        self.panel(hero)

        panel = pygame.Rect(hero.right + 24, 40, W - hero.right - 64, H - 88)
        self.panel(panel)
        px = panel.x + 32
        right = panel.right - 32
        self.caps("01 / Configuration", th.FG3, (px, panel.y + 28))
        self.caps(f"Field {m.i + 1:02d} / {len(m.ITEMS):02d}", th.FG3, (right, panel.y + 28), "topright")
        self.text("SET UP YOUR RACE.", self.f_head, th.FG, (px - 2, panel.y + 48))
        top = panel.y + 112
        self.hair(th.BORDER, (panel.x, top), (panel.right - 1, top))

        opts = {
            "mode": (["Classic", "Arena"], m.mode,
                     ["Exact DLD rules", "DLD + 5 AI rules: fog, coins, attacks"]),
            "players": (["Solo", "Duo"], m.players,
                        ["You drive and co-drive", "Two people, one keyboard"]),
            "difficulty": (["Fair", "Rookie", "Unleashed"], m.difficulty,
                           ["Human-speed reactions", "Fair, plus mistakes", "No limits at all"]),
        }
        labels = {"mode": "Mode", "players": "Players", "difficulty": "AI difficulty",
                  "ai": "AI version", "name": "Player name"}
        row_h = 68
        y = top
        for i, item in enumerate(m.ITEMS):
            sel = i == m.i
            if item == "start":
                btn = pygame.Rect(px, panel.bottom - 32 - 72, right - px, 72)
                if sel:
                    self.fill(btn, th.FG, 4)
                    fg = th.BG
                else:
                    self.frame(btn, th.FG, 4)
                    fg = th.FG
                self.text("START RACE", self.f_btn, fg, (btn.x + 24, btn.centery), "midleft")
                self.text("→", self.f_btn, fg, (btn.right - 24, btn.centery), "midright")
                self.keycap("ENTER", (btn.right - 52, btn.centery), fg, "midright")
                continue
            row = pygame.Rect(panel.x + 1, y, panel.w - 2, row_h)
            if sel:
                self.fill(row, th.SURFACE)
                self.fill((row.x, row.y, 2, row.h), th.ACCENT)
            self.hair(th.BORDER, (panel.x, row.bottom), (panel.right - 1, row.bottom))
            self.caps(f"{i + 1:02d}", th.ACCENT if sel else th.FG3, (px, y + 17))
            self.caps(labels[item], th.FG if sel else th.FG2, (px + 28, y + 17))
            desc_col = th.FG2 if sel else th.FG3
            cy = row.centery
            if item in opts:
                names, cur, descs = opts[item]
                self.text(descs[cur], self.f_small, desc_col, (px + 28, y + 36))
                self.toggle(names, cur, right, cy, sel)
            elif item == "ai":
                self.text("Trained model to race against", self.f_small, desc_col, (px + 28, y + 36))
                ver = m.versions[m.ai].upper()
                label = f"<  {ver}  >" if sel else ver
                w = self.tw(self.f_ctl, label) + 24
                box = pygame.Rect(0, 0, int(w), 30)
                box.midright = (right, cy)
                self.fill(box, th.FG, 4)
                self.text(label, self.f_ctl, th.BG, box.center, "center")
            elif item == "name":
                hint = "Typing. Enter to save" if m.editing else ("Enter to edit" if sel else "Shown on the scoreboard")
                self.text(hint, self.f_small, desc_col, (px + 28, y + 36))
                field = pygame.Rect(0, 0, 204, 34)
                field.midright = (right, cy)
                if m.editing:
                    self.fill(field, th.BG, 4)
                self.frame(field, th.FG if m.editing else (th.BORDER_HI if sel else th.BORDER), 4)
                tr = self.text(f"> {m.name}", self.f_val, th.FG if (sel or m.editing) else th.FG2,
                               (field.x + 12, field.centery), "midleft")
                if m.editing:
                    if self.blink():
                        self.fill((tr.right + 2, field.centery - 8, 8, 16), th.ACCENT)
                else:
                    self.text("_", self.f_val, th.FG3, (tr.right + 1, field.centery), "midleft")
            y += row_h
        self.legend((("↑ ↓", "Choose"), ("← →", "Change"), ("ENTER", "Select")), (W / 2, H - 24))

    def fog(self, lit):
        """The dark rows of an Arena road: solid void with a dot screen, a dashed limit line and a
        short fade so the first visible row slides out from under it instead of popping in."""
        th = self.t
        key = (lit, th.name, S)
        s = self._fog.get(key)
        if s is None:
            limit = lit * CELL
            h = limit + CELL // 2
            s = pygame.Surface((P(ROAD_W), P(h)), pygame.SRCALPHA)
            s.fill((*th.BG, 255), (0, 0, P(ROAD_W), P(limit)))
            for i in range(P(limit), P(h)):
                a = int(235 * (1 - (i - P(limit)) / (P(h) - P(limit))) ** 2)
                pygame.draw.line(s, (*th.BG, a), (0, i), (P(ROAD_W), i))
            for gy in range(8, limit, 8):
                for gx in range(8, ROAD_W, 8):
                    s.fill((*th.GRID_MAJOR, 255), (P(gx), P(gy), max(1, P(1)), max(1, P(1))))
            self.dash(th.BORDER_HI, (0, limit), (ROAD_W, limit), 4, 4, s)
            lbl = self.caps_img("No signal", th.FG3)
            box = lbl.get_rect(center=(P(ROAD_W / 2), P(limit / 2)))
            s.fill((*th.BG, 255), box.inflate(P(16), P(8)))
            s.blit(lbl, box)
            self._fog[key] = s
        return s

    def draw_car(self, x, team):
        """Car, sliding smoothly between lanes."""
        th = self.t
        g = self.game
        target = x + self.shown_lane(team) * CELL + 5
        cur = self.car_x[team]
        trail = self._trail[team]
        if cur is None or abs(cur - target) > CELL * 2.5:
            cur = target
            trail.clear()
        else:
            cur += (target - cur) * min(1.0, self.frame_dt * 45)
            if abs(cur - target) < 0.3:
                cur = target
        self.car_x[team] = cur
        cx = cur - 5 + CELL / 2
        cy = ROAD_Y + 7 * CELL + CELL / 2
        now = pygame.time.get_ticks()
        trail.append((now, cx))
        while trail and now - trail[0][0] > 160:
            trail.pop(0)
        col = th.ACCENT if g.teams[team].hit_flash and (g.mclk // 2) % 2 else th.FG
        for ts, gx in trail[:-1:4]:
            if abs(gx - cx) > 3:
                ghost = pygame.Rect(0, 0, 22, 32)
                ghost.center = (gx, cy)
                self.fill(ghost, (*col, int(70 * (1 - (now - ts) / 160))), 11)
        spd = self.shown_speed(team)
        for sx in (-5, 5):
            self.line(th.FG3, (cx + sx, cy + 18), (cx + sx, min(ROAD_Y + ROAD_H - 1, cy + 18 + 2 * spd)), 1)
        car = pygame.Rect(0, 0, 22, 32)
        car.center = (cx, cy)
        self.fill(car, col, 11)
        if team == 0:
            self.fill((car.x + 6, car.y + 6, 10, 3), th.BG, 1)
        else:
            self.fill(car.inflate(-4, -4), th.BG, 9)
            self.dot(car.center, 3, col)

    def hud_cells(self, x, y, team):
        """Score, velocity, lives and charges under a road."""
        th = self.t
        g = self.game
        tm = g.teams[team]
        widths = (120, 104, 84, 76) if g.rules.attacks else (152, 128, 104)
        cells = []
        cx = x
        for i, w in enumerate(widths):
            if i:
                self.line(th.BORDER, (cx, y), (cx, y + 64), 1)
            cells.append(cx + (12 if i else 0))
            cx += w
        self.caps("Score", th.FG3, (cells[0], y))
        self.text(f"{tm.score:04d}", self.f_score, th.FG, (cells[0] - 2, y + 12))

        spd = self.shown_speed(team)
        self.caps("Velocity", th.FG3, (cells[1], y))
        for i in range(4):
            r = (cells[1] + i * 20, y + 20, 16, 12)
            if spd >= i:
                self.fill(r, th.FG)
            else:
                self.frame(r, th.BORDER_HI)
        self.text(f"{MCLK_HZ / SPEED_DIVS[spd]:.2f} ROW/S", self.f_mono, th.FG2, (cells[1], y + 40))

        self.caps("Integrity", th.FG3, (cells[2], y))
        low = tm.lives == 1
        for i in range(3):
            r = (cells[2] + i * 15, y + 18, 10, 16)
            if tm.lives > i:
                self.fill(r, th.ACCENT if low else th.FG)
            else:
                self.frame(r, th.BORDER_HI)
        self.text(f"{max(0, tm.lives)}/3", self.f_mono, th.ACCENT if low else th.FG2, (cells[2], y + 40))

        if g.rules.attacks:
            n = g.rules.max_charges
            self.caps("Charges", th.FG3, (cells[3], y))
            for i in range(n):
                bx = cells[3] + i * 16
                tri = [(P(bx), P(y + 33)), (P(bx + 6), P(y + 21)), (P(bx + 12), P(y + 33))]
                if tm.charges > i:
                    pygame.draw.polygon(self.screen, th.FG, tri)
                else:
                    pygame.draw.polygon(self.screen, th.BORDER_HI, tri, max(1, P(1)))
            self.text(f"{tm.charges}/{n}", self.f_mono, th.FG2, (cells[3], y + 40))

    def draw_road(self, x, team, idx, tag, title, chip):
        """One road card: grid, rows, car, fog and HUD."""
        th = self.t
        g = self.game
        tm = g.teams[team]
        lit = g.rules.lit_from
        card = pygame.Rect(x - PAD, CARD_Y, CARD_W, CARD_H)
        self.panel(card)
        self.caps(f"{idx:02d}", th.FG3, (x, CARD_Y + 18))
        mark = pygame.Rect(x + 22, CARD_Y + 19, 8, 8)
        if team == 0:
            self.fill(mark, th.FG)
        else:
            self.frame(mark, th.FG)
            self.fill((mark.x + 3, mark.y + 3, 2, 2), th.FG)
        self.caps(tag, th.FG2, (x + 38, CARD_Y + 18))
        self.text(title.upper(), self.f_title, th.FG, (x - 1, CARD_Y + 32))
        self.chip(chip, (card.right - PAD, CARD_Y + 14))
        lane = self.shown_lane(team)
        self.caps(f"Grid pos {chr(65 + lane)}-{ROWS:02d}", th.FG3, (card.right - PAD, CARD_Y + 46), "topright")

        board = (x, ROAD_Y, ROAD_W, ROAD_H)
        off = self.scroll(team) * CELL
        prev_clip = self.screen.get_clip()
        self.screen.set_clip(self._phys(board))
        # rows scroll down by `off`; axes and crosshair stay fixed
        for r in range(-1, ROWS + 1):
            ry = ROAD_Y + r * CELL + off
            self.hair(th.GRID, (x, ry), (x + ROAD_W, ry))
        for l in range(1, LANES):
            self.hair(th.GRID_MAJOR if l == LANES // 2 else th.GRID, (x + l * CELL, ROAD_Y), (x + l * CELL, ROAD_Y + ROAD_H))
        my = ROAD_Y + ROAD_H / 2
        self.hair(th.GRID_MAJOR, (x, my), (x + ROAD_W, my))
        for r in range(-1, ROWS + 1, 2):
            for l in range(2, LANES, 2):
                px, py = x + l * CELL, ROAD_Y + r * CELL + off
                self.hair(th.GRID_MAJOR, (px - 3, py), (px + 3, py))
                self.hair(th.GRID_MAJOR, (px, py - 3), (px, py + 3))
        mx = x + ROAD_W / 2
        for d in (-1, 1):
            self.line(th.FG3, (mx + d * 5, my), (mx + d * 14, my), 1)
            self.line(th.FG3, (mx, my + d * 5), (mx, my + d * 14), 1)
        for r in range(-1, ROWS):
            if r < max(0, lit):
                continue
            ry = ROAD_Y + r * CELL + off
            mask, coin, kind = tm.road[r]
            for l in range(LANES):
                rect = pygame.Rect(x + l * CELL + 6, ry + 6, CELL - 12, CELL - 12)
                if (mask >> l) & 1:
                    if kind == 2:
                        # an attack-dropped barrier: hatched, so it reads apart from road barriers
                        self.frame(rect, th.ACCENT, 2, width=2)
                        road_clip = self.screen.get_clip()
                        self.screen.set_clip(road_clip.clip(self._phys(rect)))
                        for k in range(-rect.h, rect.w, 7):
                            self.line(th.ACCENT, (rect.x + k, rect.bottom), (rect.x + k + rect.h, rect.y), 1)
                        self.screen.set_clip(road_clip)
                    else:
                        self.fill(rect, th.ACCENT, 2)
                elif coin == l:
                    pygame.draw.circle(self.screen, th.FG, (P(rect.centerx), P(rect.centery)), P(9), max(1, P(1.5)))
                    self.dot(rect.center, 2.5, th.FG)
        self.draw_car(x, team)
        self.screen.set_clip(prev_clip)
        if lit:
            self.screen.blit(self.fog(lit), (P(x), P(ROAD_Y)))
        self.frame(board, th.BORDER_HI)
        self.corners(board, th.FG)
        for l in range(LANES):
            self.caps(chr(65 + l), th.FG if l == lane else th.FG3, (x + l * CELL + CELL / 2, ROAD_Y - 14), "center")
        for r in range(ROWS):
            self.caps(f"{r + 1}", th.FG if r == ROWS - 1 else th.FG3, (x - 12, ROAD_Y + r * CELL + CELL / 2), "center")

        self.hud_cells(x, ROAD_Y + ROAD_H + 16, team)

    def draw_xray(self):
        """AI X-ray: plan, belief and P(win)."""
        th = self.t
        x = self.ai.xray()
        g = self.game
        risk = x.get("risk")
        lane = g.teams[0].lane
        off = self.scroll(0) * CELL
        surf = pygame.Surface((P(ROAD_W), P(ROAD_H)), pygame.SRCALPHA)
        if risk is not None:
            for t in range(1, min(len(risk), ROWS - 1) + 1):
                r = ROWS - 1 - t
                for l in range(LANES):
                    p = float(risk[t - 1][l])
                    if p > 0.02 and r < g.rules.lit_from:
                        cell = (l * CELL + 6, r * CELL + 6 + off, CELL - 12, CELL - 12)
                        self.fill(cell, (*th.ACCENT, int(25 + 110 * p)), 2, surf)
                        self.frame(cell, (*th.ACCENT, int(80 + 175 * p)), 2, surf=surf)
        plan = x.get("plan") or []
        car_x = (self.car_x[0] - LEFT_X - 5) if self.car_x[0] is not None else lane * CELL
        prev = (car_x + CELL // 2, 7 * CELL + CELL // 2)
        for t, l in enumerate(plan[:ROWS - 1], start=1):
            pt = (l * CELL + CELL // 2, (ROWS - 1 - t) * CELL + CELL // 2 + off)
            self.line((*th.FG, 170), prev, pt, 1.5, surf)
            self.fill((pt[0] - 4, pt[1] - 4, 8, 8), (*th.FG, 235), 0, surf)
            self.fill((pt[0] - 2, pt[1] - 2, 4, 4), (*th.BG, 255), 0, surf)
            prev = pt
        self.screen.blit(surf, (P(LEFT_X), P(ROAD_Y)))

        cd = x.get("codriver") or {}
        dspeed = cd.get("dspeed")
        dec = {-1: "slower", 0: "hold", 1: "faster"}.get(dspeed, "-") if dspeed is not None else "-"
        pwin = float(x.get("p_win") or 0)
        rows = [
            ("LFSR cand.", x.get("candidates")),
            ("Entropy", f"{float(x.get('entropy') or 0):.1f} bit"),
            ("Safe rows", x.get("safe_horizon")),
            ("Trap ahead", "yes" if x.get("trap") else "no"),
            ("Speed goal", x.get("target_speed")),
            ("Decision", dec + ("+atk" if cd.get("fire") else "")),
            ("Search", f"{cd.get('nodes', 0)} nodes"),
            ("Your style", x.get("style")),
            ("Reaction", f"{x.get('delay_ms', 0)} ms"),
        ]
        pw = RIGHT_X - PAD - (LEFT_X + ROAD_W + PAD) - 28
        panel = pygame.Rect(0, CARD_Y, pw, 108 + 24 * len(rows))
        panel.centerx = W // 2
        self.panel(panel, th.SURFACE, th.BORDER_HI)
        ix, rx = panel.x + 16, panel.right - 16
        if self.blink():
            self.dot((ix + 3, panel.y + 21), 3, th.ACCENT)
        self.caps("AI X-ray", th.FG, (ix + 12, panel.y + 15))
        self.caps("Live", th.FG3, (rx, panel.y + 15), "topright")
        self.hair(th.BORDER_HI, (panel.x, panel.y + 38), (panel.right - 1, panel.y + 38))
        self.caps("P(AI wins)", th.FG3, (ix, panel.y + 52))
        self.text(f"{pwin:.2f}", self.f_num, th.FG, (rx, panel.y + 46), "topright")
        n = 16
        bw = (rx - ix - (n - 1) * 3) / n
        for i in range(n):
            r = (ix + i * (bw + 3), panel.y + 76, bw, 8)
            if i < round(pwin * n):
                self.fill(r, th.FG)
            else:
                self.fill(r, th.BORDER)
        y = panel.y + 104
        for k, v in rows:
            self.hair(th.BORDER, (ix, y - 6), (rx, y - 6))
            self.caps(k, th.FG3, (ix, y + 1))
            self.text(str(v)[:11], self.f_mono, th.FG, (rx, y - 1), "topright")
            y += 24

    def top_bar(self):
        """Top bar: mode, status, session score and clock."""
        th = self.t
        g = self.game
        w = sum(r == "WIN_B" for r in self.results)
        l = sum(r == "WIN_A" for r in self.results)
        bar = pygame.Rect(40, 24, W - 80, 64)
        self.panel(bar)
        self.logo((bar.x + 16, bar.y + 16))
        self.caps("Twin Track", th.FG, (bar.x + 60, bar.y + 17), font=self.f_brand, track=1.5)
        self.caps("Human vs Machine", th.FG3, (bar.x + 60, bar.y + 37))

        live = g.fsm == FSM_RACE
        status = {FSM_IDLE: "Standby", FSM_RACE: "Racing", FSM_OVER: "Finished"}[g.fsm]
        cells = (("Mode", g.rules.name.upper()), ("Status", status.upper()),
                 ("Session", f"H {w} : {l} AI"), ("AI level", self.difficulty.upper()))
        cx = bar.x + 300
        for label, val in cells:
            self.line(th.BORDER, (cx, bar.y), (cx, bar.bottom - 1), 1)
            self.caps(label, th.FG3, (cx + 16, bar.y + 14))
            vx = cx + 16
            if label == "Status":
                if live:
                    if self.blink():
                        self.dot((vx + 4, bar.y + 41), 4, th.ACCENT)
                else:
                    self.frame((vx, bar.y + 37, 8, 8), th.FG3 if g.fsm == FSM_OVER else th.FG2)
                vx += 16
            self.text(val, self.f_val, th.FG, (vx, bar.y + 41), "midleft")
            cx += 128
        self.line(th.BORDER, (cx, bar.y), (cx, bar.bottom - 1), 1)

        left = TIMER_TICKS - g.timer
        secs = left * 16 / MCLK_HZ
        warn = g.timer >= WARN_FROM and live
        hot = th.ACCENT if warn else th.FG
        self.text(f"{int(secs // 60)}:{int(secs % 60):02d}", self.f_timer, hot, (bar.right - 20, bar.centery), "midright")
        rx = cx + 16
        self.caps("T-minus", th.FG3, (rx, bar.y + 14))
        n = 40
        on = round(n * left / TIMER_TICKS)
        for i in range(n):
            tx = rx + i * 4
            tall = i % 10 == 0
            self.line(hot if i < on else th.BORDER_HI, (tx, bar.y + (34 if tall else 38)), (tx, bar.y + 48), 1)

    def draw_game(self):
        """Race screen."""
        th = self.t
        g = self.game
        w = sum(r == "WIN_B" for r in self.results)
        l = sum(r == "WIN_A" for r in self.results)
        self.top_bar()
        self.draw_road(LEFT_X, 0, 1, "Machine", f"AI {self.ai_version}", self.difficulty)
        self.draw_road(RIGHT_X, 1, 2, "Human", self.menu.name, "Solo" if self.solo else "Duo")

        cx = W / 2
        cy = ROAD_Y + ROAD_H / 2
        if self.xray and g.fsm == FSM_RACE:
            self.draw_xray()
        else:
            for y0, y1 in ((CARD_Y + 16, cy - 64), (cy + 64, CARD_Y + CARD_H - 16)):
                self.dash(th.BORDER, (cx, y0), (cx, y1), 2, 4)
            for r in range(ROWS + 1):
                ty = ROAD_Y + r * CELL
                if abs(ty - cy) > 60:
                    self.line(th.BORDER_HI, (cx - 4, ty), (cx + 4, ty), 1)
            self.dm("VS", (cx, cy - 18), 5, th.FG3)
            lw = self.caps_img("AI X-ray", th.FG2).get_width() / S
            kx = cx - (34 + 8 + lw) / 2
            self.keycap("X", (kx, cy + 28), th.FG2)
            self.caps("AI X-ray", th.FG2, (kx + 34 + 8, cy + 28), "midleft")

        self.legend((("← →", "Steer"), ("W / S", "Velocity"), ("E", "Attack"), ("X", "X-ray"),
                     ("ESC", "Menu")), (W / 2, H - 28))

        if g.fsm == FSM_IDLE:
            self.modal("Standby", "READY.", ["Steer with ← →   Velocity with W / S   Attack with E"],
                       th.BORDER_HI, ("ENTER", "Start race"))
        elif g.fsm == FSM_OVER:
            title, edge = {"WIN_A": ("THE MACHINE WINS.", th.ACCENT), "WIN_B": ("YOU WIN.", th.FG),
                           "DRAW": ("A DRAW.", th.BORDER_HI)}[g.result or "DRAW"]
            a, b = g.teams[0].score, g.teams[1].score
            self.modal("Result", title, [f"FINAL     AI {a:04d}  :  {b:04d} HUMAN",
                                         f"SESSION   HUMAN {w}  :  {l} AI"],
                       edge, ("ENTER ×2", "Race again"), esc=True)

    def backdrop(self):
        """Blurred copy of the race behind a dialog (cached; blurring every frame is slow)."""
        th = self.t
        g = self.game
        key = (id(g), g.fsm, th.name, len(self.results), self.xray)
        cached = self._backdrop
        if cached is None or cached[0] != key:
            sw, sh = self.screen.get_size()
            small = pygame.transform.smoothscale(self.screen, (max(1, sw // 4), max(1, sh // 4)))
            small = pygame.transform.gaussian_blur(small, 3)
            frost = pygame.transform.smoothscale(small, (sw, sh))
            veil = pygame.Surface((sw, sh), pygame.SRCALPHA)
            veil.fill((*th.BG, 150))
            frost.blit(veil, (0, 0))
            cached = self._backdrop = (key, frost)
        self.screen.blit(cached[1], (0, 0))

    def modal(self, tag, title, lines, edge, action, esc=False):
        """Centred dialog for the ready and result screens."""
        th = self.t
        g = self.game
        self.backdrop()
        box = pygame.Rect(0, 0, 640, 280)
        box.center = (W // 2, H // 2 + 16)
        self.fill(box, (*th.SURFACE, 240), 8)
        self.frame(box, edge, 8)
        bx = box.x + 32
        if edge == th.ACCENT:
            self.dot((bx + 4, box.y + 30), 4, th.ACCENT)
        else:
            self.frame((bx, box.y + 26, 8, 8), th.FG2)
        self.caps(tag, th.FG2, (bx + 18, box.y + 24))
        self.caps(f"{g.rules.name} / AI {self.ai_version} / {self.difficulty}", th.FG3,
                  (box.right - 32, box.y + 24), "topright")
        self.hair(th.BORDER_HI, (box.x, box.y + 48), (box.right - 1, box.y + 48))
        font = self.f_modal
        if self.tw(font, title) > box.w - 64:
            font = self.f_head
        self.text(title, font, th.FG, (bx - 2, box.y + 60))
        for i, ln in enumerate(lines):
            self.text(ln, self.f_mono, th.FG2, (bx, box.y + 134 + i * 20))
        key, label = action
        btn = pygame.Rect(bx, box.bottom - 32 - 48, 280, 48)
        self.fill(btn, th.FG, 4)
        self.text(label.upper(), self.f_brand, th.BG, (btn.x + 16, btn.centery), "midleft")
        self.keycap(key, (btn.right - 14, btn.centery), th.BG, "midright")
        if esc:
            kr = self.keycap("ESC", (box.right - 32 - self.caps_img("Menu", th.FG2).get_width() / S - 8,
                                     btn.centery), th.FG2, "midright")
            self.caps("Menu", th.FG2, (kr.right + 8, btn.centery), "midleft")


def main():
    App().run()


if __name__ == "__main__":
    main()
