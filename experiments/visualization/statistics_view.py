import pygame

from quality_env import ACCEPT, INSPECT, REJECT

from .table import display_number, draw_table
from .theme import ACTION_LABELS, AMBER, BORDER, GREEN, INSET, MUTED, OUTCOME_COLORS, RED, TEAL, format_q, reward_color


HISTORY_PANEL = pygame.Rect(421, 318, 599, 284)
REPLAY_BUTTON = pygame.Rect(842, 567, 158, 29)
SCROLL_UP = pygame.Rect(934, 328, 30, 27)
SCROLL_DOWN = pygame.Rect(970, 328, 30, 27)
VISIBLE_ROWS = 5
HISTORY_COLUMNS = (
    ("Nr", 45, True), ("Płytka", 55, True), ("Skany¹", 74, False), ("Akcja", 104, False),
    ("Q", 84, True), ("Pkt", 59, True), ("Budżet²", 79, True), ("Wynik", 65, False),
)
HISTORY_TABLE = pygame.Rect(435, 392, sum(column[1] for column in HISTORY_COLUMNS), 152)
FILTERS = (
    ("Wszystkie", 81, lambda row: True),
    ("Inspekcje", 75, lambda row: row.action == INSPECT),
    ("Akceptacje", 82, lambda row: row.action == ACCEPT),
    ("Odrzucenia", 87, lambda row: row.action == REJECT),
    ("Błędy", 59, lambda row: row.outcome in ("FP", "FN")),
    ("FP", 36, lambda row: row.outcome == "FP"),
    ("FN", 36, lambda row: row.outcome == "FN"),
)


class StatisticsView:
    def __init__(self):
        self.filter_index = 0
        self.offset = 0
        x = HISTORY_PANEL.left + 18
        self.filter_buttons = []
        for _, width, _ in FILTERS:
            self.filter_buttons.append(pygame.Rect(x, 361, width, 27))
            x += width + 6

    def reset(self):
        self.offset = 0

    def records(self, simulation):
        matches = FILTERS[self.filter_index][2]
        return [row for row in reversed(simulation.history) if matches(row)]

    def scroll(self, rows, delta):
        self.offset = min(max(self.offset + delta, 0), max(0, len(rows) - VISIBLE_ROWS))

    def click(self, position, simulation):
        if SCROLL_UP.collidepoint(position):
            self.scroll(self.records(simulation), -1)
        elif SCROLL_DOWN.collidepoint(position):
            self.scroll(self.records(simulation), 1)
        for index, rect in enumerate(self.filter_buttons):
            if rect.collidepoint(position):
                self.filter_index = index
                self.reset()
                break

    def render(self, view, simulation, mouse, pending_scan=None):
        self.matrix(view, simulation.stats)
        self.chart(view, simulation.stats.rewards)
        self.metrics(view, simulation)
        self.history(view, simulation, mouse, pending_scan)

    def matrix(self, view, stats):
        view.card((36, 88, 369, 218))
        view.text("Macierz pomyłek", (54, 100), "heading")
        view.text("Rzeczywista", (54, 137), "small", MUTED)
        view.text("Akceptacja", (144, 137), "small", MUTED)
        view.text("Odrzucenie", (270, 137), "small", MUTED)
        view.text("Wadliwa", (54, 177), "body")
        view.text("Poprawna", (54, 241), "body")
        cells = (
            (144, 157, "FN", "Przeoczona wada", RED),
            (270, 157, "TP", "Trafne odrzucenie", GREEN),
            (144, 221, "TN", "Trafna akceptacja", GREEN),
            (270, 221, "FP", "Błędne odrzucenie", AMBER),
        )
        for x, y, code, label, color in cells:
            view.card((x, y, 117, 55), INSET, color)
            view.text(f"{stats.outcomes[code]} · {code}", (x + 8, y + 3), "heading", color)
            view.text(label, (x + 8, y + 32), "tiny", MUTED)

    def chart(self, view, rewards):
        view.card((421, 88, 599, 218))
        view.text_in("Skumulowana nagroda", (439, 98, 315, 34), "heading")
        view.text_in(f"{display_number(rewards[-1], signed=True)} pkt", (760, 98, 240, 34), "heading",
                     reward_color(rewards[-1]), align="right")
        view.text_in("Nagroda [pkt]", (439, 133, 122, 21), "small", MUTED)
        graph = pygame.Rect(529, 160, 461, 98)
        low, high = min(rewards), max(rewards)
        margin = max(1, round((high - low) * 0.1))
        low, high = low - margin, high + margin
        steps = len(rewards) - 1

        def point(step, reward):
            x = graph.left + round(step * graph.width / max(1, steps))
            y = graph.bottom - round((reward - low) * graph.height / (high - low))
            return x, y

        for label in sorted({low, 0, high}):
            _, y = point(0, label)
            pygame.draw.line(view.surface, MUTED if label == 0 else BORDER, (graph.left, y), (graph.right, y))
            # Unikaj nakładania opisów zera i skrajnej wartości przy jednostronnym przebiegu.
            if label == 0 or abs(y - point(0, 0)[1]) >= 15:
                view.text_in(display_number(label), (439, y - 10, graph.left - 451, 20), "small", MUTED, align="right")
        points = [point(index, reward) for index, reward in enumerate(rewards)]
        for index, (start, end) in enumerate(zip(points, points[1:]), start=1):
            color = reward_color(rewards[index] - rewards[index - 1])
            pygame.draw.line(view.surface, color, start, end, width=2)
            if steps <= 45:
                pygame.draw.circle(view.surface, color, end, 3)
        pygame.draw.circle(view.surface, TEAL, points[-1], 4)
        for step in sorted({0, steps // 2, steps}):
            view.text(str(step), (point(step, 0)[0], 263), "small", MUTED, "midtop")
        view.text("Numer akcji", (graph.centerx, 281), "small", MUTED, "midtop")

    def metrics(self, view, simulation):
        stats, env = simulation.stats, simulation.env
        view.card((36, 318, 369, 284))
        title = "Podsumowanie partii" if simulation.state is None else "Statystyki partii"
        view.text(title, (54, 329), "heading")
        metrics = stats.metrics()
        accuracy = metrics.pop("Skuteczność")
        accuracy_label = "—" if accuracy is None else f"{display_number(100 * accuracy, 1)}%"
        view.card((54, 360, 333, 46), INSET, TEAL)
        view.text_in("Skuteczność klasyfikacji", (65, 366, 202, 32), "small")
        view.text_in(accuracy_label, (270, 366, 106, 32), "heading", TEAL, align="right")
        view.text_in(f"Trafne / błędne  {stats.correct} / {stats.incorrect}", (54, 410, 164, 23), "small")
        view.text_in(f"Akcept. / odrzuc.  {stats.accepted} / {stats.rejected}", (222, 410, 165, 23), "small")
        view.text_in(f"Inspekcje  {stats.inspections} użyte · {env.remaining_budget} pozostało", (54, 434, 333, 21), "small")
        metric_columns = (
            (54, 145, ("Precyzja", "Czułość", "F1")),
            (219, 168, ("Przeoczone wady", "Błędne odrzucenia", "Śr. nagroda")),
        )
        for x, width, labels in metric_columns:
            for index, label in enumerate(labels):
                value = metrics[label]
                y = 459 + index * 21
                if value is None:
                    display = "—"
                elif label == "Śr. nagroda":
                    display = f"{format_q(value)} pkt"
                else:
                    display = f"{value:.1%}".replace(".", ",")
                label_width = 79 if label == "Śr. nagroda" or x == 54 else 114
                view.text_in(label, (x, y, label_width, 20), "small", MUTED)
                view.text_in(display, (x + label_width + 5, y, width - label_width - 5, 20), "small", align="right")
        view.text_in("— · metryka bez danych do wyznaczenia", (54, 521, 333, 19), "small", MUTED)
        pygame.draw.line(view.surface, BORDER, (54, 542), (386, 542))
        view.text_in(f"{env.batch_size} płytek · budżet {env.inspection_budget} · błędy skanów {env.basic_error:.0%} / {env.detailed_error:.0%}",
                     (54, 545, 333, 19), "small", MUTED)
        rewards = env.rewards
        view.text_in(f"TP {rewards.reject_defective:+d} · TN {rewards.accept_good:+d} · FP {rewards.reject_good:+d} · "
                     f"FN {rewards.accept_defective:+d} · inspekcja {rewards.inspect:+d}", (54, 563, 333, 19), "small", MUTED)
        seed_label = "—" if simulation.seed is None else str(simulation.seed)
        view.text_in(f"Ziarno {seed_label} · partia {simulation.batch_number}", (54, 581, 333, 19), "small", MUTED)

    def history(self, view, simulation, mouse, pending_scan):
        view.card(HISTORY_PANEL)
        rows = self.records(simulation)
        self.scroll(rows, 0)
        view.text("Historia akcji", (439, 329), "heading")
        visible_end = min(self.offset + VISIBLE_ROWS, len(rows))
        position = f"{self.offset + 1}–{visible_end} / {len(rows)}" if rows else "0 akcji"
        view.text(position, (917, 335), "small", MUTED, "topright")
        view.small_button(SCROLL_UP, "↑", mouse, enabled=self.offset > 0)
        view.small_button(SCROLL_DOWN, "↓", mouse, enabled=visible_end < len(rows))
        for index, (rect, (label, _, _)) in enumerate(zip(self.filter_buttons, FILTERS, strict=True)):
            view.small_button(rect, label, mouse, primary=index == self.filter_index)

        table_rows = []
        for row in rows[self.offset:visible_end]:
            scan = "…" if row is pending_scan else row.detailed_scan or "—"
            values = (row.number, row.plate_number, f"{row.before[2]} / {scan}", ACTION_LABELS[row.action],
                      format_q(row.q_value), display_number(row.reward, signed=True),
                      display_number(row.remaining_budget), row.outcome or "—")
            colors = (MUTED, None, None, None, MUTED, reward_color(row.reward), None, OUTCOME_COLORS[row.outcome])
            table_rows.append(zip(values, colors, strict=True))
        draw_table(view, HISTORY_TABLE, HISTORY_COLUMNS, table_rows, row_height=25)
        if not rows:
            view.text("Brak akcji spełniających filtr.", (439, 429), "body", MUTED)
        view.text_in("¹ Podstawowy / szczegółowy     ² Po akcji", (439, 545, 390, 18), "small", MUTED)
        losses = sorted((row for row in simulation.history if row.reward < 0), key=lambda row: row.reward)[:2]
        if losses:
            text = " · ".join(f"#{row.number} {row.outcome or ACTION_LABELS[row.action]} {row.reward:+d} pkt" for row in losses)
            view.text_in(f"Największe straty  {text}", (439, 568, 390, 24), "small", MUTED)
        view.small_button(REPLAY_BUTTON, "Powtórz tę partię", mouse, enabled=bool(simulation.history))
