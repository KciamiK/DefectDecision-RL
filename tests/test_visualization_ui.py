import sys
from pathlib import Path

import pytest

pygame = pytest.importorskip("pygame")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

import visualize_agent as gui
from quality_env import RewardConfig
from visualization.animation import Animation
from visualization.experiment_views import (
    COMPARISON_TABLE, COMPARE_BUTTON, CURRENT_BATCH_BUTTON, ComparisonView, SettingsView,
)
from visualization.experiments import EnvironmentConfig, ExperimentSession, TrainingConfig
from visualization.plate_renderer import PlateRenderer
from visualization import production_view
from visualization.statistics_view import HISTORY_TABLE
from visualization.table import display_number
from visualization.viewport import Display, WindowViewport, logical_position, viewport


@pytest.mark.parametrize("size", [(1280, 720), (1366, 768), (1920, 1080), (2560, 1440)])
def test_viewport_maps_clicks_and_letterbox(size):
    rect = viewport(size)
    assert logical_position(rect.topleft, rect) == (0, 0)
    x, y = logical_position(rect.center, rect)
    assert abs(x - gui.SIZE[0] // 2) <= 1 and abs(y - gui.SIZE[1] // 2) <= 1
    assert logical_position((0, 0), rect) == (-1, -1)


def test_renderer_cache_preserves_policy_and_environment_rng():
    session = ExperimentSession(EnvironmentConfig(), TrainingConfig(episodes=25), 2026)
    simulation = session.simulation
    env_state = simulation.env.rng.getstate()
    agent_state = simulation.policy.rng.getstate()
    renderer = PlateRenderer()
    first = renderer.surface((2026, 1), simulation.plate)
    assert first is renderer.surface((2026, 1), simulation.plate)
    another = renderer.surface((2026, 2), simulation.plate)
    assert another is not first and len(renderer.cache) == 1
    assert simulation.env.rng.getstate() == env_state
    assert simulation.policy.rng.getstate() == agent_state


def test_settings_validation_and_agent_filter():
    session = ExperimentSession(EnvironmentConfig(), TrainingConfig(episodes=80), 2026)
    settings = SettingsView(session)
    settings.inputs.values["basic_error"] = "nan"
    with pytest.raises(ValueError, match="od 0 do 1"):
        settings.configuration()
    settings.inputs.values["basic_error"] = "0,40"
    settings.inputs.values["inspection_budget"] = "-1"
    with pytest.raises(ValueError, match="Budżet"):
        settings.configuration()
    settings.inputs.values["inspection_budget"] = "0"
    env, _, _, _ = settings.configuration()
    assert env.basic_error == 0.4 and env.inspection_budget == 0
    comparison = ComparisonView(2026)
    comparison.click(comparison.agents["Q-learning"].center, session)
    assert comparison.enabled == {"Heuristic", "Random"}


def test_playback_deadlines_pause_and_stop():
    session = ExperimentSession(EnvironmentConfig(batch_size=1, inspection_budget=0), TrainingConfig(), 2026, "Heuristic")
    simulation = session.simulation
    playback = gui.AutoPlayback()
    playback.toggle(100)
    playback.update(simulation, 1099, simulation.advance)
    assert not simulation.history
    playback.change_speed(1, 200)
    assert playback.speed == 2 and playback.next_step_at == 700
    playback.pause()
    playback.update(simulation, 710, simulation.advance)
    assert not simulation.history
    playback.toggle(710)
    playback.update(simulation, 1210, simulation.advance)
    assert len(simulation.history) == 1 and not playback.running


def test_animation_uses_prior_plate_and_can_be_skipped():
    session = ExperimentSession(EnvironmentConfig(), TrainingConfig(), 2026, "Heuristic")
    simulation = session.simulation
    prior = simulation.plate
    record = simulation.advance()
    animation = Animation()
    animation.begin(200, 2, prior, record)
    current = animation.active(200)
    assert current.plate is prior and current.decision is record
    assert current.progress(200) == 0
    animation.skip()
    assert animation.active(300) is None and len(simulation.history) == 1


def test_conveyor_keeps_next_plate_queued_and_tokens_separate(monkeypatch):
    pygame.font.init()
    session = ExperimentSession(EnvironmentConfig(inspection_budget=0), TrainingConfig(), 2026, "Heuristic")
    simulation = session.simulation
    previous_plate = simulation.plate
    decision = simulation.advance()
    animation = Animation()
    animation.begin(0, 1, previous_plate, decision)
    transition = animation.active(0)
    view = gui.SimulatorView(pygame.Surface(gui.SIZE), session)
    assert production_view.shown_plate(simulation, transition, 0.5).number == 1
    assert [plate.number for plate in production_view.queued_plates(simulation, transition, 0.5)] == [2, 3, 4]
    assert production_view.shown_plate(simulation, transition, 0.7).number == 2
    assert [plate.number for plate in production_view.queued_plates(simulation, transition, 0.7)] == [3, 4, 5]
    centers = []
    monkeypatch.setattr(production_view, "draw_token", lambda view, x, label, color: centers.append(x))
    for frame in range(100):
        production_view.draw_track(view, simulation, transition, frame / 100)
        ordered = sorted(centers)
        assert all(right - left >= 38 for left, right in zip(ordered, ordered[1:]))
        centers.clear()


def test_headless_window_single_step_confirm_reset_and_tab_switch(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    session = ExperimentSession(EnvironmentConfig(), TrainingConfig(episodes=20), 2026, "Heuristic")
    render = gui.SimulatorView.render
    frame = 0

    def post_key(key):
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=key, mod=0))

    def click(rect):
        pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=rect.center))

    def scripted(self, running_session, playback, mouse, animation, now):
        nonlocal frame
        render(self, running_session, playback, mouse, animation, now)
        frame += 1
        if frame == 1:
            post_key(pygame.K_p)
            for _ in range(3):
                post_key(pygame.K_SPACE)
        elif frame == 2:
            assert len(session.simulation.history) == 1 and animation.active(now) is not None
            click(gui.TABS["statistics"][0])
        elif frame == 3:
            assert self.tab == "statistics" and len(session.simulation.history) == 1
            post_key(pygame.K_n)
        elif frame == 4:
            assert self.pending_reset == "new" and len(session.simulation.history) == 1
            click(gui.CONFIRM_RESET)
        elif frame == 5:
            assert session.simulation.batch_number == 2 and not session.simulation.history
            click(gui.TABS["comparison"][0])
        elif frame == 6:
            assert self.tab == "comparison"
            click(gui.TABS["settings"][0])
        elif frame == 7:
            assert self.tab == "settings"
            post_key(pygame.K_ESCAPE)
        else:
            pytest.fail("Pętla zdarzeń nie zakończyła pracy.")

    monkeypatch.setattr(gui.SimulatorView, "render", scripted)
    gui.run_window(session)
    assert frame == 7


def record_bounded_text(view, monkeypatch):
    calls = []
    draw = view.text_in

    def measure(value, bounds, *args, **kwargs):
        painted, visible = draw(value, bounds, *args, **kwargs)
        calls.append((str(value), pygame.Rect(bounds), painted, visible))
        return painted, visible

    monkeypatch.setattr(view, "text_in", measure)
    return calls


def test_large_experiment_and_history_numbers_fit_own_cells(monkeypatch):
    pygame.font.init()
    rewards = RewardConfig(accept_good=9999, accept_defective=-9999, reject_good=-9999,
                           reject_defective=9999, inspect=-9999)
    session = ExperimentSession(EnvironmentConfig(batch_size=2000, inspection_budget=100000, rewards=rewards),
                                TrainingConfig(), 2026, "Heuristic")
    view = gui.SimulatorView(pygame.Surface(gui.SIZE), session)
    trace = record_bounded_text(view, monkeypatch)
    view.comparison.enabled = {"Heuristic", "Random"}
    view.comparison.inputs.values["count"] = "9"
    try:
        view.comparison.click(COMPARE_BUTTON.center, session)
        session.job.future.result(timeout=15)
        session.poll()
        view.tab = "comparison"
        view.render(session, gui.AutoPlayback(), (-1, -1), Animation(), 0)
        cells = [call for call in trace if COMPARISON_TABLE.contains(call[1])]
        assert cells and all(bounds.contains(painted) and value == visible for value, bounds, painted, visible in cells)
        for row in session.comparison[3]:
            assert abs(row["mean"]) > 1_000_000
            mean_text = display_number(row["mean"], 3, signed=True)
            deviation_text = f"± {display_number(row['reward_sd'], 3)}"
            _, mean_cell, mean_painted, _ = next(call for call in cells if call[0] == mean_text)
            _, deviation_cell, deviation_painted, _ = next(call for call in cells if call[0] == deviation_text)
            assert mean_cell.right == mean_painted.right == deviation_cell.right == deviation_painted.right
            assert mean_painted.bottom <= deviation_painted.top

        while session.simulation.state is not None:
            session.simulation.advance()
        trace.clear()
        view.tab = "statistics"
        view.render(session, gui.AutoPlayback(), (-1, -1), Animation(), 0)
        cells = [call for call in trace if HISTORY_TABLE.contains(call[1])]
        assert cells and all(bounds.contains(painted) and value == visible for value, bounds, painted, visible in cells)
        assert any(value == display_number(9999, signed=True) for value, *_ in cells)
    finally:
        session.close()


def test_comparison_history_identifies_changed_form_and_original_batch():
    session = ExperimentSession(EnvironmentConfig(), TrainingConfig(), 2026, "Heuristic")
    view = ComparisonView(2026)
    view.enabled = {"Heuristic", "Random"}
    try:
        view.click(CURRENT_BATCH_BUTTON.center, session)
        session.job.future.result(timeout=10)
        session.poll()
        assert view.result_label(session.comparison, 1) == ("Partia #1 · ziarno akcji 2026", False)
        view.inputs.values["seed"] = "7"
        assert view.result_label(session.comparison, 1)[1]
        view.inputs.values["seed"] = "2026"
        view.inputs.values["count"] = "99"
        assert view.result_label(session.comparison, 1)[1]
        view.inputs.values["count"] = "200"
        view.click(view.agents["Random"].center, session)
        assert view.result_label(session.comparison, 1)[1]
        view.click(view.agents["Random"].center, session)
        session.next_batch()
        assert view.result_label(session.comparison, 2) == ("Partia #1 · ziarno akcji 2026", True)
    finally:
        session.close()


@pytest.mark.parametrize("size", [(960, 600), (1280, 720), (1366, 768), (1920, 1080)])
def test_window_layout_renders_tabs_dialogs_and_maps_visible_controls(size, monkeypatch):
    pygame.font.init()
    session = ExperimentSession(EnvironmentConfig(), TrainingConfig(), 2026, "Heuristic")
    view = gui.SimulatorView(pygame.Surface(gui.SIZE), session)
    record = session.simulation.advance()
    trace = record_bounded_text(view, monkeypatch)
    animation = Animation()
    playback = gui.AutoPlayback()
    playback.toggle(0)
    for tab, (rect, _) in gui.TABS.items():
        view.tab = tab
        layout = WindowViewport(size)
        view.render(session, playback, (-1, -1), animation, 0)
        assert layout.image(view.surface).get_size() == layout.rect.size
        for target in (rect.center, gui.NEXT_BUTTON.center):
            point = layout.position(layout.screen_position(target))
            assert all(abs(a - b) <= 1 for a, b in zip(point, target, strict=True))
        assert all(bounds.contains(painted) for _, bounds, painted, _ in trace)
        trace.clear()

    view.tab = "simulation"
    for detail, reset in ((record, None), (None, "new")):
        view.detail, view.pending_reset = detail, reset
        layout = WindowViewport(size, scroll=1000)
        view.render(session, playback, (-1, -1), animation, 0)
        assert layout.image(view.surface).get_size() == layout.rect.size
        assert all(bounds.contains(painted) for _, bounds, painted, _ in trace)
        trace.clear()
    if size == (960, 600):
        top = WindowViewport(size)
        assert top.max_scroll > 0
        assert top.screen_position((700, 601)) is None
        assert layout.position(layout.screen_position((700, 601)))[1] == pytest.approx(601, abs=1)


def test_display_fullscreen_round_trip(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pygame.display.init()
    try:
        display = Display()
        display.toggle_fullscreen()
        assert display.fullscreen and pygame.display.get_surface().get_flags() & pygame.FULLSCREEN
        settings = gui.TABS["settings"][0]
        assert settings.collidepoint(display.position(display.layout().screen_position(settings.center)))
        display.toggle_fullscreen()
        assert not display.fullscreen
        assert gui.NEXT_BUTTON.collidepoint(display.position(display.layout().screen_position(gui.NEXT_BUTTON.center)))
    finally:
        pygame.display.quit()


def test_window_handles_clicks_and_scrolling_after_resize(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    session = ExperimentSession(EnvironmentConfig(), TrainingConfig(episodes=20), 2026, "Heuristic")
    render = gui.SimulatorView.render
    frame = 0

    def click(rect, scroll=0):
        layout = WindowViewport(pygame.display.get_window_size(), scroll)
        pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=layout.screen_position(rect.center)))

    def scripted(self, running_session, playback, mouse, animation, now):
        nonlocal frame
        render(self, running_session, playback, mouse, animation, now)
        frame += 1
        if frame == 1:
            pygame.display.set_mode((960, 600), pygame.RESIZABLE)
            pygame.event.post(pygame.event.Event(pygame.VIDEORESIZE, w=960, h=600))
            click(gui.TABS["settings"][0])
        elif frame == 2:
            assert self.tab == "settings"
            pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_PAGEDOWN, mod=0))
            click(gui.VISUAL_ANIMATION, scroll=999)
        elif frame == 3:
            assert not animation.enabled
            pygame.display.set_mode((1280, 720), pygame.RESIZABLE)
            pygame.event.post(pygame.event.Event(pygame.VIDEORESIZE, w=1280, h=720))
            click(gui.TABS["simulation"][0])
            click(gui.NEXT_BUTTON)
        elif frame == 4:
            assert self.tab == "simulation" and len(session.simulation.history) == 1
            pygame.event.post(pygame.event.Event(pygame.QUIT))
        else:
            pytest.fail("Pętla zdarzeń nie zakończyła pracy.")

    monkeypatch.setattr(gui.SimulatorView, "render", scripted)
    gui.run_window(session)
    assert frame == 4


def test_fullscreen_can_be_toggled_from_header_and_escape_closes_modal_first(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    session = ExperimentSession(EnvironmentConfig(), TrainingConfig(episodes=20), 2026, "Heuristic")
    render = gui.SimulatorView.render
    frame = 0

    def key(code):
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=code, mod=0))

    def click(rect):
        layout = WindowViewport(pygame.display.get_window_size())
        pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=layout.screen_position(rect.center)))

    def scripted(self, running_session, playback, mouse, animation, now):
        nonlocal frame
        render(self, running_session, playback, mouse, animation, now)
        frame += 1
        if frame == 1:
            key(pygame.K_v)
            key(pygame.K_SPACE)
            key(pygame.K_F8)
        elif frame == 2:
            assert self.fullscreen and len(session.simulation.history) == 1
            key(pygame.K_n)
        elif frame == 3:
            assert self.fullscreen and self.pending_reset == "new"
            key(pygame.K_ESCAPE)
        elif frame == 4:
            assert self.fullscreen and self.pending_reset is None
            click(gui.DISPLAY_MODE_BUTTON)
        elif frame == 5:
            assert not self.fullscreen and len(session.simulation.history) == 1
            pygame.event.post(pygame.event.Event(pygame.QUIT))
        else:
            pytest.fail("Pętla zdarzeń nie zakończyła pracy.")

    monkeypatch.setattr(gui.SimulatorView, "render", scripted)
    gui.run_window(session)
    assert frame == 5


def test_compact_scrollbar_drags_without_moving_the_footer(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pygame.display.init()
    try:
        display = Display()
        pygame.display.set_mode((960, 600), pygame.RESIZABLE)
        layout = display.layout()
        _, thumb = layout.scrollbar()
        grab = (thumb.centerx * 960 // layout.size[0], thumb.centery * 600 // layout.size[1])
        footer = layout.screen_position(gui.NEXT_BUTTON.center)
        assert display.scrollbar_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=grab))
        assert display.scrollbar_event(pygame.event.Event(pygame.MOUSEMOTION, pos=(grab[0], 590)))
        assert display.scroll == layout.max_scroll
        assert display.layout().screen_position(gui.NEXT_BUTTON.center) == footer
        assert display.scrollbar_event(pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=(grab[0], 590)))
        assert display.scrollbar_grab is None
    finally:
        pygame.display.quit()
