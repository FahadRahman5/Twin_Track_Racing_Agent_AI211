"""Headless smoke tests for the Pygame client: every screen renders at
both pixel densities, and the instant-feedback helpers never disagree with the engine."""
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pytest  # noqa: E402

pygame = pytest.importorskip("pygame")

from twintrack.engine.constants import FSM_OVER, FSM_RACE  # noqa: E402
from twintrack.play import main as play  # noqa: E402


@pytest.fixture(params=[1, 2], ids=["1x", "2x"])
def app(request, tmp_path, monkeypatch):
    # finished matches are logged as cohort 'human' training data: never let tests write to data/raw
    monkeypatch.setattr(play, "RAW", str(tmp_path))
    a = play.App(scale=request.param)
    yield a
    pygame.quit()


def key(k, uni=""):
    return pygame.event.Event(pygame.KEYDOWN, key=k, unicode=uni, mod=0)


def test_every_screen_renders(app):
    for i in range(len(app.menu.ITEMS)):
        app.menu.i = i
        app.draw()
    app.new_session()
    app.draw()                                    # idle modal
    app.start_race()
    for n in range(120):
        app.step()
        app.acc = (n % 7) / 7 / play.MCLK_HZ      # mid-tick frames exercise smooth scrolling
        app.xray = n % 2 == 0
        app.draw()
    while not app.game.over:
        app.step()
    app.draw()                                    # result modal
    assert app.screen.get_size() == (play.P(play.W), play.P(play.H))


def test_predicted_lane_matches_engine(app):
    """What the car shows right after a key press must be where the engine puts it next tick."""
    app.new_session()
    app.start_race()
    g = app.game
    for n in range(400):
        if g.fsm != FSM_RACE:
            break
        if n % 3 == 0:
            app.on_key(key(pygame.K_LEFT if (n // 9) % 2 else pygame.K_RIGHT))
        shown = app.shown_lane(1)
        app.step()
        assert g.teams[1].lane == shown


def test_scroll_fraction_bounded_and_monotone(app):
    app.new_session()
    app.start_race()
    g = app.game
    last = {0: -1.0, 1: -1.0}
    steps = {0: g.teams[0].road_steps, 1: g.teams[1].road_steps}
    for _ in range(300):
        if g.fsm == FSM_OVER:
            break
        for sub in range(4):
            app.acc = sub / 4 / play.MCLK_HZ
            for t in (0, 1):
                f = app.scroll(t)
                assert 0.0 <= f < 1.0
                if g.teams[t].road_steps == steps[t]:
                    assert f >= last[t] - 1e-9
                last[t] = f
        app.acc = 0.0
        app.step()
        for t in (0, 1):
            if g.teams[t].road_steps != steps[t]:
                steps[t] = g.teams[t].road_steps
                last[t] = -1.0


def test_empty_name_falls_back(app):
    app.menu.name = ""
    app.new_session()
    assert app.menu.name == "player"
