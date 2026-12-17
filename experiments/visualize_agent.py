import argparse
import os

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame

from train_q_learning import TRAINING_EPISODES

from quality_env import INSPECT
from visualization.animation import Animation
from visualization.decision_view import CLOSE_DETAILS, DETAILS_BUTTON, draw_details, draw_q_values, heuristic_rule
from visualization.experiment_views import VISUAL_ANIMATION, VISUAL_FULLSCREEN, ComparisonView, SettingsView
from visualization.experiments import AGENTS, DEFAULT_SEED, Q_LEARNING, EnvironmentConfig, ExperimentSession, TrainingConfig
from visualization.plate_renderer import PlateRenderer
from visualization.production_view import draw_action_status, draw_production, shown_plate
from visualization.statistics_view import HISTORY_PANEL, REPLAY_BUTTON, StatisticsView
from visualization.theme import (
    ACTION_LABELS, AMBER, BACKGROUND, BORDER, INSET, MUTED, PANEL, RED, RISK_LABELS, SCAN_LABELS, TEAL, TEXT,
    decision_detail, format_q, reward_color,
)
from visualization.viewport import Display, FOOTER_START, HEADER_END, SIZE


TABS = {
    "simulation": (pygame.Rect(510, 16, 110, 38), "Symulacja"),
    "statistics": (pygame.Rect(629, 16, 110, 38), "Statystyki"),
    "comparison": (pygame.Rect(748, 16, 153, 38), "Porównanie agentów"),
    "settings": (pygame.Rect(910, 16, 110, 38), "Ustawienia"),
}
NEXT_BUTTON = pygame.Rect(826, 621, 194, 40)
RESET_BUTTON = pygame.Rect(650, 621, 160, 40)
AUTO_BUTTON = pygame.Rect(268, 621, 168, 40)
SLOWER_BUTTON = pygame.Rect(452, 621, 36, 40)
FASTER_BUTTON = pygame.Rect(598, 621, 36, 40)
ANIMATION_BUTTON = pygame.Rect(36, 621, 107, 40)
SKIP_BUTTON = pygame.Rect(151, 621, 101, 40)
DISPLAY_MODE_BUTTON = pygame.Rect(897, 56, 123, 24)
CONFIRM_RESET = pygame.Rect(546, 372, 160, 38)
CANCEL_RESET = pygame.Rect(391, 372, 140, 38)
SPEEDS = (0.5, 1, 2, 4)
KEY_COMMANDS = {
    pygame.K_ESCAPE: "quit",
    pygame.K_SPACE: "step",
    pygame.K_n: "reset",
    pygame.K_a: "auto",
    pygame.K_LEFT: "slower",
    pygame.K_RIGHT: "faster",
    pygame.K_F11: "fullscreen",
    pygame.K_F8: "fullscreen",
    pygame.K_v: "animation",
    pygame.K_p: "skip",
}
BUTTON_COMMANDS = (
    (NEXT_BUTTON, "step"), (RESET_BUTTON, "reset"), (AUTO_BUTTON, "auto"),
    (SLOWER_BUTTON, "slower"), (FASTER_BUTTON, "faster"),
    (ANIMATION_BUTTON, "animation"), (SKIP_BUTTON, "skip"),
    (DISPLAY_MODE_BUTTON, "fullscreen"),
)


class AutoPlayback:
    def __init__(self):
        self.speed_index = SPEEDS.index(1)
        self.next_step_at = None

    @property
    def speed(self):
        return SPEEDS[self.speed_index]

    @property
    def running(self):
        return self.next_step_at is not None

    def schedule(self, now):
        self.next_step_at = now + round(1000 / self.speed)

    def pause(self):
        self.next_step_at = None

    def toggle(self, now):
        if self.running:
            self.pause()
        else:
            self.schedule(now)

    def change_speed(self, direction, now):
        new_index = min(max(self.speed_index + direction, 0), len(SPEEDS) - 1)
        if new_index != self.speed_index:
            self.speed_index = new_index
            if self.running:
                self.schedule(now)

    def update(self, simulation, now, step):
        if self.next_step_at is None or now < self.next_step_at:
            return
        step()
        if simulation.env.done:
            self.pause()
        else:
            self.schedule(now)


class SimulatorView:
    def __init__(self, surface, session):
        self.surface = surface
        self.statistics = StatisticsView()
        self.settings = SettingsView(session)
        self.comparison = ComparisonView(session.evaluation_seed)
        self.plates = PlateRenderer()
        self.tab = "simulation"
        self.detail = None
        self.pending_reset = None
        self.pending_configuration = None
        self.fullscreen = False
        self.mouse = (-1, -1)
        self.tooltip = None
        self.fonts = {
            "title": pygame.font.SysFont("segoeui", 34, bold=True),
            "heading": pygame.font.SysFont("segoeui", 23, bold=True),
            "body": pygame.font.SysFont("segoeui", 16),
            "small": pygame.font.SysFont("segoeui", 14),
            "tiny": pygame.font.SysFont("segoeui", 12),
            "button": pygame.font.SysFont("segoeui", 16, bold=True),
            "compact": pygame.font.SysFont("segoeui", 13, bold=True),
        }

    def text(self, value, position, style="body", color=TEXT, align="topleft"):
        label = self.fonts[style].render(value, True, color)
        self.surface.blit(label, label.get_rect(**{align: position}))

    def text_in(self, value, bounds, style="body", color=TEXT, *, align="left"):
        bounds = pygame.Rect(bounds)
        font = self.fonts[style]
        text = str(value)
        if font.size(text)[0] > bounds.width:
            if bounds.collidepoint(self.mouse):
                self.tooltip = text
            while text and font.size(text + "…")[0] > bounds.width:
                text = text[:-1]
            text = text.rstrip() + "…"
        label = font.render(text, True, color)
        if label.get_height() > bounds.height:
            ink = label.get_bounding_rect()
            if 0 < ink.height <= bounds.height:
                label = label.subsurface(0, ink.top, label.get_width(), ink.height)
        anchor = {"left": "midleft", "right": "midright", "center": "center"}[align]
        position = label.get_rect(**{anchor: getattr(bounds, anchor)})
        old_clip = self.surface.get_clip()
        self.surface.set_clip(old_clip.clip(bounds))
        self.surface.blit(label, position)
        self.surface.set_clip(old_clip)
        return position, text

    def draw_tooltip(self):
        width = min(728, self.fonts["small"].size(self.tooltip)[0] + 24)
        x = min(max(16, self.mouse[0] - width // 2), SIZE[0] - width - 16)
        y = self.mouse[1] - 42 if self.mouse[1] > 44 else self.mouse[1] + 16
        rect = pygame.Rect(x, y, width, 32)
        self.card(rect, INSET, TEAL)
        self.text_in(self.tooltip, rect.inflate(-20, -4), "small")

    def card(self, rect, fill=PANEL, border=BORDER):
        pygame.draw.rect(self.surface, fill, rect, border_radius=12)
        pygame.draw.rect(self.surface, border, rect, width=1, border_radius=12)

    def render(self, session, playback, mouse, animation, now):
        self.mouse = mouse
        self.tooltip = None
        simulation = session.simulation
        env = simulation.env
        transition = animation.active(now)
        progress = transition.progress(now) if transition is not None else 0
        self.surface.fill(BACKGROUND)
        self.text_in("Symulator kontroli jakości", (36, 9, 455, 46), "title")
        strategy = AGENTS[session.strategy]
        if session.strategy == Q_LEARNING:
            strategy = f"Q-learning · {session.training.episodes} epizodów treningu · ε = 0 podczas pokazu"
        self.text_in(strategy, (36, 55, 460, 23), "small", MUTED)
        mode = "Tryb automatyczny" if playback.running else "Tryb ręczny"
        for key, (rect, label) in TABS.items():
            self.button(rect, label, mouse, primary=self.tab == key,
                        font="compact" if key == "comparison" else "button")
        self.text_in(mode, (738, 57, 145, 21), "small", TEAL if playback.running else MUTED, align="right")
        self.small_button(DISPLAY_MODE_BUTTON, "Tryb okna" if self.fullscreen else "Pełny ekran", mouse)
        if self.tab == "settings":
            self.settings.render(self, session, mouse, animations_enabled=animation.enabled, fullscreen=self.fullscreen)
        elif self.tab == "comparison":
            self.comparison.render(self, session, mouse)
        elif self.tab == "statistics":
            pending = transition.decision if transition is not None else None
            pending_scan = pending if pending is not None and pending.action == INSPECT else None
            self.statistics.render(self, simulation, mouse, pending_scan)
        else:
            self.simulation_panels(session, transition, progress)
            self.small_button(DETAILS_BUTTON, "Szczegóły", mouse,
                              enabled=bool(simulation.history) and transition is None)
        if self.tab in ("simulation", "statistics"):
            self.controls(playback, env.done, mouse, animation.enabled, transition is not None, session.can_play)
            if not session.can_play:
                message = "Trwa trening. Postęp jest w ustawieniach." if session.job_kind == "train" and session.job else "Wytrenuj zgodną politykę w zakładce Ustawienia."
                self.text(message, (36, 605), "tiny", AMBER)
        if self.detail is not None:
            draw_details(self, self.detail, mouse, session.strategy)
        if self.pending_reset is not None:
            self.reset_dialog(mouse)
        if self.tooltip and self.detail is None and self.pending_reset is None:
            self.draw_tooltip()

    def simulation_panels(self, session, transition, progress):
        simulation = session.simulation
        env, stats = simulation.env, simulation.stats
        metrics = (
            ("Partia", str(simulation.batch_number), TEXT),
            ("Sprawdzone płytki", f"{env.index} / {env.batch_size}", TEXT),
            ("Pozostałe inspekcje", f"{env.remaining_budget} / {env.inspection_budget}", TEXT),
            ("Suma nagród", f"{stats.total_reward:+d} pkt", reward_color(stats.total_reward)),
        )
        for index, (label, value, color) in enumerate(metrics):
            x = 36 + index * 250
            self.card((x, 84, 234, 72))
            self.text(label, (x + 16, 94), "small", MUTED)
            self.text(value, (x + 16, 114), "heading", color)
            if index == 1:
                pygame.draw.rect(self.surface, BORDER, (x + 16, 143, 202, 3), border_radius=2)
                width = round(202 * env.index / env.batch_size)
                if width:
                    pygame.draw.rect(self.surface, TEAL, (x + 16, 143, width, 3), border_radius=2)

        self.plate_panel(simulation, transition, progress)
        self.agent_panel(session, transition, progress)

    def plate_panel(self, simulation, transition, progress):
        plate = shown_plate(simulation, transition, progress)
        self.card((36, 176, 594, 426))
        heading = "Ostatnia płytka" if simulation.env.done else "Płytka"
        self.text(f"{heading} #{plate.number:02d}", (56, 192), "heading")
        self.text_in("Rzeczywiste cechy płytki widzi obserwator.", (56, 217, 527, 22), "small", MUTED)
        draw_production(self, simulation, transition, progress)

        defective = plate.is_defective()
        status = "Wadliwa" if defective else "Poprawna"
        self.text(f"Stan płytki · {status}", (56, 498), "body", RED if defective else TEAL)
        features = (
            ("Rysy", plate.scratches), ("Pęknięcia", plate.cracks),
            ("Błędy otworów", plate.hole_errors), ("Korozja", plate.corrosion),
        )
        for index, (label, severity) in enumerate(features):
            x = 56 + index * 140
            self.card((x, 528, 134, 56), INSET)
            self.text(label, (x + 12, 535), "small", MUTED)
            self.text(f"{severity} / 3", (x + 12, 554), "body", AMBER if severity else TEXT)

    def agent_panel(self, session, transition, progress):
        simulation = session.simulation
        self.card((650, 176, 370, 426))
        self.text("Obserwacja agenta", (670, 192), "heading")
        if transition is not None:
            draw_action_status(self, transition, progress, simulation.env.done)
        elif simulation.state is None:
            self.text("Partia zakończona", (670, 230), "body", TEAL)
            self.text(f"Trafne decyzje: {simulation.stats.correct} / {simulation.env.batch_size}", (670, 254))
            used = simulation.env.inspection_budget - simulation.env.remaining_budget
            self.text(f"Inspekcje: {used}", (850, 254))
        else:
            _, _, risk, scan = simulation.state
            risk_label, risk_color = RISK_LABELS[risk]
            scan_label, scan_color = SCAN_LABELS[scan]
            self.text("Skan podstawowy", (670, 231), "small", MUTED)
            self.text_in(risk_label, (670, 248, 154, 28), "body", risk_color)
            self.text("Skan szczegółowy", (834, 231), "small", MUTED)
            self.text_in(scan_label, (834, 248, 166, 28), "body", scan_color)

        pygame.draw.line(self.surface, BORDER, (670, 282), (1000, 282))
        if session.strategy != Q_LEARNING:
            self.text("Reguła wyboru", (670, 289), "heading")
            if session.strategy == "Random":
                self.text("Losowanie spośród dostępnych akcji.", (670, 333), color=MUTED)
            elif simulation.history and transition is None:
                self.text(heuristic_rule(simulation.history[-1]), (670, 333), color=MUTED)
            else:
                self.text("Reguła uwzględnia ryzyko i dostępny skan.", (670, 333), color=MUTED)
        elif not session.can_play:
            self.text("Wartości Q", (670, 289), "heading")
            self.text("Oczekują na wytrenowaną politykę.", (670, 338), "body", MUTED)
        elif transition is None:
            draw_q_values(self, simulation)
        else:
            self.text("Wartości Q", (670, 289), "heading")
            self.text("Aktualizacja po animacji", (670, 338), "body", MUTED)
        pygame.draw.line(self.surface, BORDER, (670, 400), (1000, 400))
        self.text("Ostatnie akcje", (670, 410), "heading")
        history = simulation.history[:-1] if transition is not None and transition.decision is not None else simulation.history
        if not history and transition is None and session.can_play:
            self.text("Spacja wykonuje pierwszą akcję.", (670, 450), "body", MUTED)
        for index, decision in enumerate(reversed(history[-3:])):
            y = 445 + index * 49
            self.card((670, y, 330, 44), INSET, TEAL if index == 0 else BORDER)
            self.text_in(f"#{decision.plate_number:02d} · {ACTION_LABELS[decision.action]}",
                         (682, y + 2, 222, 21), "button" if index == 0 else "body")
            self.text_in(decision_detail(decision), (682, y + 22, 185, 19), "small", MUTED)
            self.text_in(f"{decision.reward:+d} pkt", (908, y + 2, 81, 21), "body",
                         reward_color(decision.reward), align="right")
            if decision.q_value is not None:
                self.text_in(f"Q {format_q(decision.q_value)}", (872, y + 22, 117, 19), "small", MUTED, align="right")

    def controls(self, playback, done, mouse, animation_enabled, animating, can_play):
        self.small_button(ANIMATION_BUTTON, "Animacje: wł." if animation_enabled else "Animacje: wył.", mouse)
        self.small_button(SKIP_BUTTON, "Pomiń", mouse, enabled=animating)
        auto_label = "Wstrzymaj" if playback.running else "Włącz automat"
        self.button(AUTO_BUTTON, auto_label, mouse, enabled=can_play and not done)
        self.button(SLOWER_BUTTON, "−", mouse, enabled=playback.speed > SPEEDS[0])
        self.button(FASTER_BUTTON, "+", mouse, enabled=playback.speed < SPEEDS[-1])
        speed = f"{playback.speed:g}".replace(".", ",")
        self.text_in(f"Tempo {speed}×", (492, 621, 102, 40), "small", MUTED, align="center")
        self.button(RESET_BUTTON, "Nowa partia", mouse)
        self.button(NEXT_BUTTON, "Następny krok", mouse, primary=True,
                    enabled=can_play and not done and not animating)

    def reset_dialog(self, mouse):
        shade = pygame.Surface(SIZE, pygame.SRCALPHA)
        shade.fill((0, 0, 0, 165))
        self.surface.blit(shade, (0, 0))
        self.card((329, 261, 398, 169))
        self.text("Przerwać bieżącą partię?", (351, 282), "heading")
        self.text("Postęp i historia tej próby zostaną wyzerowane.", (351, 328), "small", MUTED)
        self.button(CANCEL_RESET, "Anuluj", mouse)
        self.button(CONFIRM_RESET, "Przerwij partię", mouse, primary=True)

    def small_button(self, rect, label, mouse, **options):
        self.button(rect, label, mouse, font="compact", **options)

    def button(self, rect, label, mouse, *, primary=False, enabled=True, font="button"):
        fill = TEAL if primary and enabled else INSET
        if enabled and rect.collidepoint(mouse):
            fill = "#a2efdf" if primary else BORDER
        pygame.draw.rect(self.surface, fill, rect, border_radius=8)
        if not primary or not enabled:
            pygame.draw.rect(self.surface, BORDER, rect, width=1, border_radius=8)
        color = BACKGROUND if primary and enabled else TEXT if enabled else MUTED
        self.text_in(label, rect.inflate(-12, -4), font, color, align="center")


def control_command(event):
    if event.type == pygame.QUIT:
        return "quit"
    if event.type == pygame.KEYDOWN:
        return KEY_COMMANDS.get(event.key)
    if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
        return next((command for rect, command in BUTTON_COMMANDS if rect.collidepoint(event.pos)), None)
    return None


def run_window(session):
    pygame.display.init()
    pygame.font.init()
    try:
        pygame.display.set_caption("DefectDecision-RL · Symulator kontroli jakości")
        display = Display()
        view = SimulatorView(pygame.Surface(SIZE), session)
        clock = pygame.time.Clock()
        playback = AutoPlayback()
        animation = Animation()
        animation.begin(pygame.time.get_ticks(), playback.speed, session.simulation.plate)
        pygame.key.start_text_input()
        session.train()

        def step(now):
            simulation = session.simulation
            old_plate = simulation.plate
            decision = simulation.advance()
            if decision is not None:
                animation.begin(now, playback.speed, old_plate, decision)

        def reset_batch(request, now, *, confirmed=False):
            simulation = session.simulation
            playback.pause()
            if simulation.history and not simulation.env.done and not confirmed:
                view.pending_reset = request
                return
            animation.skip()
            if request == "configuration":
                session.apply(*view.pending_configuration)
                view.pending_configuration = None
                view.comparison.inputs.values["seed"] = str(session.evaluation_seed)
                view.comparison.error = ""
            else:
                session.next_batch(replay=request == "replay")
            view.statistics.reset()
            view.pending_reset = None
            animation.begin(now, playback.speed, session.simulation.plate)

        while True:
            now = pygame.time.get_ticks()
            session.poll()
            stepped = False
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return
                if event.type == pygame.VIDEORESIZE:
                    display.resize(event.w, event.h)
                if view.pending_reset is None and view.detail is None and display.scrollbar_event(event):
                    continue
                left_click = event.type == pygame.MOUSEBUTTONDOWN and event.button == 1
                if left_click:
                    position = display.position(event.pos)
                    event = pygame.event.Event(event.type, {**event.dict, "pos": position})
                command = control_command(event)
                if view.pending_reset is not None:
                    if command == "quit" or (left_click and CANCEL_RESET.collidepoint(event.pos)):
                        view.pending_reset = None
                        view.pending_configuration = None
                    elif left_click and CONFIRM_RESET.collidepoint(event.pos):
                        reset_batch(view.pending_reset, now, confirmed=True)
                    continue
                if view.detail is not None:
                    if command == "quit" or (left_click and CLOSE_DETAILS.collidepoint(event.pos)):
                        view.detail = None
                    continue
                if command == "fullscreen" or (command == "quit" and display.fullscreen):
                    display.toggle_fullscreen()
                    continue
                if left_click:
                    tab = next((name for name, (rect, _) in TABS.items() if rect.collidepoint(event.pos)), None)
                    if tab is not None:
                        view.tab = tab
                        display.scroll = 0
                        view.settings.inputs.focus = view.comparison.inputs.focus = None
                        continue
                if event.type == pygame.KEYDOWN and event.key in (pygame.K_PAGEUP, pygame.K_PAGEDOWN):
                    display.scroll_content(-36 if event.key == pygame.K_PAGEUP else 36)
                    continue
                if event.type == pygame.MOUSEWHEEL:
                    position = display.position(pygame.mouse.get_pos())
                    if view.tab == "statistics" and HISTORY_PANEL.collidepoint(position):
                        view.statistics.scroll(view.statistics.records(session.simulation), -event.y)
                    elif HEADER_END <= position[1] < FOOTER_START:
                        display.scroll_content(-24 * event.y)
                    continue
                if view.tab in ("settings", "comparison"):
                    experiment_view = view.settings if view.tab == "settings" else view.comparison
                    if experiment_view.inputs.event(event):
                        continue
                    if left_click:
                        if view.tab == "settings" and VISUAL_ANIMATION.collidepoint(event.pos):
                            animation.toggle()
                        elif view.tab == "settings" and VISUAL_FULLSCREEN.collidepoint(event.pos):
                            display.toggle_fullscreen()
                        config = experiment_view.click(event.pos, session)
                        active_config = (session.environment, session.training, session.evaluation_seed, session.strategy)
                        if config is not None and config != active_config:
                            view.pending_configuration = config
                            reset_batch("configuration", now)
                    if command == "quit":
                        return
                    continue

                simulation = session.simulation
                if view.tab == "statistics":
                    if left_click and HISTORY_PANEL.collidepoint(event.pos):
                        if REPLAY_BUTTON.collidepoint(event.pos) and simulation.history:
                            reset_batch("replay", now)
                        else:
                            view.statistics.click(event.pos, simulation)
                elif (left_click and DETAILS_BUTTON.collidepoint(event.pos) and simulation.history
                      and animation.active(now) is None):
                    playback.pause()
                    view.detail = simulation.history[-1]

                match command:
                    case "quit":
                        return
                    case "step" if session.can_play and not stepped and animation.active(now) is None:
                        playback.pause()
                        step(now)
                        stepped = True
                    case "reset":
                        reset_batch("new", now)
                    case "auto" if session.can_play and not simulation.env.done:
                        playback.toggle(now)
                    case "slower":
                        playback.change_speed(-1, now)
                    case "faster":
                        playback.change_speed(1, now)
                    case "animation":
                        animation.toggle()
                    case "skip":
                        animation.skip()

            if not stepped and animation.active(now) is None:
                playback.update(session.simulation, now, lambda: step(now))
            view.fullscreen = display.fullscreen
            view.render(session, playback, display.position(pygame.mouse.get_pos()), animation, now)
            display.present(view.surface)
            clock.tick(30)
    finally:
        session.close()
        pygame.quit()


def main():
    parser = argparse.ArgumentParser(description="Pokaz wytrenowanego agenta Q-learning.")
    parser.add_argument("--episodes", type=int, default=TRAINING_EPISODES)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes musi być liczbą dodatnią.")

    training = TrainingConfig(episodes=args.episodes, seed=args.seed)
    run_window(ExperimentSession(EnvironmentConfig(), training, args.seed))


if __name__ == "__main__":
    main()
