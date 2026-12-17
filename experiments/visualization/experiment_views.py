from dataclasses import fields
from math import floor, log10

import pygame

from train_q_learning import EVALUATION_EPISODES

from quality_env import RewardConfig

from .experiments import AGENTS, Q_LEARNING, EnvironmentConfig, TrainingConfig
from .table import display_number, draw_table
from .theme import AMBER, BORDER, INSET, MUTED, RED, TEAL, TEXT


APPLY_BUTTON = pygame.Rect(779, 481, 221, 39)
DEFAULTS_BUTTON = pygame.Rect(54, 481, 175, 39)
TRAIN_BUTTON = pygame.Rect(558, 395, 205, 38)
VISUAL_ANIMATION = pygame.Rect(260, 481, 167, 39)
VISUAL_FULLSCREEN = pygame.Rect(437, 481, 159, 39)
COMPARE_BUTTON = pygame.Rect(798, 168, 202, 32)
CURRENT_BATCH_BUTTON = pygame.Rect(548, 168, 235, 32)
COMPARISON_COLUMNS = (
    ("Agent", 138, False), ("Suma [pkt]", 133, True), ("Śr. nagroda", 143, True),
    ("Skuteczność", 116, True), ("TP", 58, True), ("TN", 58, True), ("FP", 58, True),
    ("FN", 58, True), ("Inspekcje", 87, True), ("Śr. inspekcje", 99, True),
)
COMPARISON_TABLE = pygame.Rect(54, 300, sum(column[1] for column in COMPARISON_COLUMNS), 156)

ENV_FIELDS = (
    ("batch_size", "Płytki w partii"), ("inspection_budget", "Budżet inspekcji"),
    ("basic_error", "Błąd skanera podstawowego (0–1)"), ("detailed_error", "Błąd skanera szczegółowego (0–1)"),
    ("evaluation_seed", "Ziarno ewaluacji"), ("reject_defective", "Trafne odrzucenie (TP)"),
    ("accept_good", "Trafna akceptacja (TN)"), ("reject_good", "Błędne odrzucenie (FP)"),
    ("accept_defective", "Przeoczona wada (FN)"), ("inspect", "Koszt inspekcji"),
)
TRAIN_FIELDS = (
    ("episodes", "Epizody treningowe"), ("alpha", "Alpha (0–1)"), ("gamma", "Gamma (0–1)"),
    ("start_epsilon", "Epsilon początkowe (0–1)"), ("end_epsilon", "Epsilon końcowe (0–1)"),
    ("seed", "Ziarno treningowe"),
)


def integer(raw, label, low=None, high=None):
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"{label}: wpisz liczbę całkowitą.") from None
    if low is not None and not low <= value <= high:
        raise ValueError(f"{label}: podaj wartość od {low} do {high}.")
    return value


def fraction(raw, label):
    try:
        value = float(raw.replace(",", "."))
    except ValueError:
        raise ValueError(f"{label}: wpisz liczbę od 0 do 1.") from None
    if not 0 <= value <= 1:
        raise ValueError(f"{label}: wpisz liczbę od 0 do 1.")
    return value


class FieldError(ValueError):
    def __init__(self, key, message):
        super().__init__(message)
        self.key = key


class NumberFields:
    def __init__(self):
        self.values = {}
        self.layout = {}
        self.label_offsets = {}
        self.focus = None
        self.replace = False

    def add(self, key, label, rect, value=None, *, label_left=None):
        self.layout[key] = label, pygame.Rect(rect)
        self.label_offsets[key] = label_left
        if value is not None:
            self.values[key] = str(value)

    def click(self, point):
        self.focus = next((key for key, (_, rect) in self.layout.items() if rect.collidepoint(point)), None)
        self.replace = self.focus is not None

    def event(self, event):
        if self.focus is None:
            return False
        if event.type == pygame.TEXTINPUT:
            addition = "".join(char for char in event.text if char in "0123456789-.,+")
            if addition:
                value = "" if self.replace else self.values[self.focus]
                self.values[self.focus] = (value + addition)[:21]
                self.replace = False
            return True
        if event.type != pygame.KEYDOWN:
            return False
        if event.key in (pygame.K_ESCAPE, pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_TAB):
            self.focus = None
        elif event.key == pygame.K_BACKSPACE:
            self.values[self.focus] = "" if self.replace else self.values[self.focus][:-1]
            self.replace = False
        elif event.key == pygame.K_a and getattr(event, "mod", 0) & pygame.KMOD_CTRL:
            self.replace = True
        return True

    def draw(self, view, mouse, *, invalid=None):
        for key, (label, rect) in self.layout.items():
            active = self.focus == key
            offset = self.label_offsets[key]
            if offset is None:
                view.text(label, (rect.left - 10, rect.centery), "small", MUTED, "midright")
            else:
                view.text_in(label, (offset, rect.y, rect.left - offset - 12, rect.height), "small",
                             RED if key == invalid else TEXT if active else MUTED)
            border = RED if key == invalid else TEAL if active or rect.collidepoint(mouse) else BORDER
            view.card(rect, BORDER if active and self.replace else INSET,
                      border)
            view.text_in(self.values[key], rect.inflate(-16, -2), "small", align="right")


def progress_bar(view, session, x, y, width):
    current, total = session.progress
    if total < 1:
        return
    fraction_done = current / total
    pygame.draw.rect(view.surface, BORDER, (x, y + 23, width, 7), border_radius=4)
    fill = round(width * fraction_done)
    if fill:
        pygame.draw.rect(view.surface, TEAL, (x, y + 23, fill, 7), border_radius=4)
    view.text(f"{current} / {total} · {fraction_done:.0%}", (x, y), "small", TEAL)


class SettingsView:
    def __init__(self, session):
        self.inputs = NumberFields()
        for start, group in ((127, ENV_FIELDS[:5]), (310, ENV_FIELDS[5:])):
            for index, (key, label) in enumerate(group):
                self.inputs.add(key, label, (318, start + index * 26, 181, 24), label_left=54)
        for index, (key, label) in enumerate(TRAIN_FIELDS):
            self.inputs.add(key, label, (792, 128 + index * 28, 208, 25), label_left=558)
        self.agents = {name: pygame.Rect(558 + index * 149, 353, 143, 30) for index, name in enumerate(AGENTS)}
        self.fill(session.environment, session.training, session.evaluation_seed, session.strategy)
        self.error = ""
        self.invalid = None

    def fill(self, environment, training, evaluation_seed, strategy):
        values = {**vars(environment), **vars(environment.rewards), **vars(training), "evaluation_seed": evaluation_seed}
        self.inputs.values = {key: str(values[key]).replace(".", ",") for key in self.inputs.layout}
        self.strategy = strategy

    def configuration(self):
        values = self.inputs.values

        def whole(key, low=None, high=None):
            return parse(key, integer, low, high)

        def part(key):
            return parse(key, fraction)

        def parse(key, parser, *limits):
            try:
                return parser(values[key], self.inputs.layout[key][0], *limits)
            except ValueError as error:
                raise FieldError(key, str(error)) from None

        rewards = RewardConfig(**{field.name: whole(field.name, -9999, 9999) for field in fields(RewardConfig)})
        environment = EnvironmentConfig(whole("batch_size", 1, 2000), whole("inspection_budget", 0, 100000),
                                        part("basic_error"), part("detailed_error"), rewards)
        training = TrainingConfig(whole("episodes", 1, 1000000), part("alpha"), part("gamma"),
                                  part("start_epsilon"), part("end_epsilon"), whole("seed"))
        return environment, training, whole("evaluation_seed"), self.strategy

    def has_changes(self, session):
        try:
            config = self.configuration()
        except ValueError:
            return True
        return config != (session.environment, session.training, session.evaluation_seed, session.strategy)

    def click(self, point, session):
        self.inputs.click(point)
        self.error = ""
        self.invalid = None
        if DEFAULTS_BUTTON.collidepoint(point):
            defaults = TrainingConfig()
            self.fill(EnvironmentConfig(), defaults, defaults.seed, Q_LEARNING)
        for name, rect in self.agents.items():
            if rect.collidepoint(point):
                self.strategy = name
        if TRAIN_BUTTON.collidepoint(point) or APPLY_BUTTON.collidepoint(point):
            if session.job is not None:
                return None
            try:
                config = self.configuration()
                if TRAIN_BUTTON.collidepoint(point):
                    if config != (session.environment, session.training, session.evaluation_seed, session.strategy):
                        raise ValueError("Najpierw zastosuj nowe ustawienia.")
                    session.train()
                else:
                    return config
            except ValueError as error:
                self.error = str(error)
                self.invalid = getattr(error, "key", None)
        return None

    def render(self, view, session, mouse, *, animations_enabled, fullscreen=False):
        view.card((36, 88, 483, 176))
        view.card((36, 274, 483, 177))
        view.card((540, 88, 480, 226))
        view.card((540, 324, 480, 127))
        view.card((36, 465, 984, 137))
        view.text("Środowisko", (54, 95), "heading")
        view.text("Nagrody i koszt inspekcji", (54, 280), "heading")
        view.text("Trening Q-learningu", (558, 95), "heading")
        view.text("Strategia w symulacji", (558, 329), "small", MUTED)
        self.inputs.draw(view, mouse, invalid=self.invalid)
        for name, rect in self.agents.items():
            view.small_button(rect, AGENTS[name], mouse, primary=self.strategy == name)
        view.button(TRAIN_BUTTON, "Wytrenuj agenta", mouse, primary=True, enabled=session.job is None)
        if session.job_kind == "train":
            progress_bar(view, session, 785, 397, 215)
        view.text_in("Epsilon zmienia się liniowo w trakcie treningu.", (558, 291, 442, 20), "small", MUTED)
        view.button(DEFAULTS_BUTTON, "Ustawienia domyślne", mouse, font="compact")
        state = "włączone" if animations_enabled else "wyłączone"
        view.button(VISUAL_ANIMATION, f"Animacje: {state}", mouse, font="compact")
        view.button(VISUAL_FULLSCREEN, "Tryb okna · F8" if fullscreen else "Pełny ekran · F8", mouse, font="compact")
        view.button(APPLY_BUTTON, "Zastosuj ustawienia", mouse, primary=True, enabled=session.job is None)
        dirty = self.has_changes(session)
        view.text_in("Niezastosowane zmiany" if dirty else "Bieżąca konfiguracja",
                     (755, 528, 245, 24), "small", AMBER if dirty else MUTED, align="right")
        status = self.error or (session.status if session.job_kind != "compare" else "")
        status = status or ("Kliknij „Zastosuj ustawienia”, aby rozpocząć nową partię." if dirty else "Ustawienia zastosowane.")
        view.text_in(status, (54, 528, 680, 24), "body", RED if self.error else TEXT)
        view.text_in("Nowe warunki środowiska lub treningu wymagają zgodnej polityki Q-learning.",
                     (54, 560, 940, 21), "small", MUTED)


class ComparisonView:
    def __init__(self, seed):
        self.inputs = NumberFields()
        self.inputs.add("count", "Partie", (110, 169, 96, 29), value=EVALUATION_EPISODES)
        self.inputs.add("seed", "Ziarno", (272, 169, 252, 29), value=seed)
        self.agents = {name: pygame.Rect(54 + index * 142, 128, 132, 28) for index, name in enumerate(AGENTS)}
        self.enabled = set(AGENTS)
        self.error = ""
        self.submitted_form = None

    def form(self):
        def normalized(value):
            try:
                return int(value)
            except ValueError:
                return value.strip()

        return (frozenset(self.enabled), normalized(self.inputs.values["count"]),
                normalized(self.inputs.values["seed"]))

    def result_label(self, comparison, current_batch):
        count, seed, batch, rows = comparison
        batch_label = f"Partia #{batch}" if batch is not None else f"{count} partii"
        seed_label = "ziarno akcji" if batch is not None else "ziarno ewaluacji"
        label = f"{batch_label} · {seed_label} {seed}"
        result_agents = {row["agent"] for row in rows}
        changed = (self.form() != self.submitted_form if self.submitted_form is not None else
                   self.enabled != result_agents or self.form()[2] != seed or (batch is None and self.form()[1] != count))
        previous = changed or (batch is not None and batch != current_batch)
        return label, previous

    def click(self, point, session):
        self.inputs.click(point)
        self.error = ""
        for name, rect in self.agents.items():
            if rect.collidepoint(point):
                self.enabled.symmetric_difference_update({name})
        current = CURRENT_BATCH_BUTTON.collidepoint(point)
        if session.job is None and (current or COMPARE_BUTTON.collidepoint(point)):
            try:
                count = 1 if current else integer(self.inputs.values["count"], "Partie", 1, 10000)
                seed = integer(self.inputs.values["seed"], "Ziarno")
                names = [name for name in AGENTS if name in self.enabled]
                session.compare(names, count, seed, current_batch=current)
                self.submitted_form = self.form()
            except ValueError as error:
                self.error = str(error)

    def render(self, view, session, mouse):
        view.card((36, 88, 984, 146))
        view.card((36, 246, 984, 356))
        view.text("Uruchomienie eksperymentu", (54, 97), "heading")
        view.text_in("Wspólne płytki i przypisane odczyty skanerów", (535, 101, 465, 22), "small", MUTED, align="right")
        self.inputs.draw(view, mouse)
        for name, rect in self.agents.items():
            view.small_button(rect, AGENTS[name], mouse, primary=name in self.enabled)
        idle = session.job is None
        view.button(CURRENT_BATCH_BUTTON, "Porównaj bieżącą partię", mouse, enabled=idle)
        view.button(COMPARE_BUTTON, "Uruchom porównanie", mouse, primary=True, enabled=idle)
        status = self.error or (session.status if session.job_kind == "compare" else "")
        view.text_in(status, (54, 204, 530, 24), "small", RED if self.error else MUTED)
        if session.job_kind == "compare" and not idle:
            x = 592
            view.text(f"{session.progress[0]} / {session.progress[1]} partii", (x, 210), "small", TEAL)
        if session.comparison is None:
            view.text("Wyniki porównania pojawią się po zakończeniu ewaluacji.", (528, 416), "body", MUTED, "center")
        else:
            self.results(view, session.comparison, session.simulation.batch_number)

    def results(self, view, comparison, current_batch):
        count, _, _, rows = comparison
        label, previous = self.result_label(comparison, current_batch)
        view.text_in("Wynik poprzedniego uruchomienia" if previous else "Wyniki eksperymentu",
                     (54, 254, 500, 35), "heading", AMBER if previous else TEXT)
        view.text_in(label, (558, 258, 444, 28), "small", MUTED, align="right")
        table_rows = []
        for row in rows:
            values = (AGENTS[row["agent"]], display_number(row["total"], signed=True),
                      mean_and_spread(row["mean"], row["reward_sd"], digits=3, signed=True),
                      mean_and_spread(row["accuracy"], row["accuracy_sd"], percent=True),
                      *(display_number(row[key]) for key in ("tp", "tn", "fp", "fn", "inspections")),
                      mean_and_spread(row["inspection_mean"], row["inspection_sd"], digits=2))
            table_rows.append([(value, None) for value in values])
        draw_table(view, COMPARISON_TABLE, COMPARISON_COLUMNS, table_rows, row_height=43)
        self.chart(view, rows, count)

    def chart(self, view, rows, count):
        view.text_in("Średnia nagroda na partię [pkt]", (54, 466, 390, 22), "body")
        note = "Kreski i ± oznaczają odchylenie standardowe między partiami" if count > 1 else "Wynik jednej partii"
        view.text_in(note, (472, 466, 530, 22), "small", MUTED, align="right")
        origin, half = 596, 377
        maximum = max(1, max(abs(row["mean"]) + (row["reward_sd"] or 0) for row in rows))
        target = maximum / 2
        unit = 10 ** floor(log10(target))
        tick = next(multiplier * unit for multiplier in (1, 2, 2.5, 5, 10) if multiplier * unit >= target)
        limit = 2 * tick
        for index in range(-2, 3):
            x = origin + round(index * half / 2)
            pygame.draw.line(view.surface, MUTED if index == 0 else BORDER, (x, 493), (x, 566))
            step = index * tick
            digits = 0 if float(step).is_integer() else 1
            view.text_in(display_number(step, digits), (x - 37, 570, 74, 22), "small", MUTED, align="center")
        for index, row in enumerate(rows):
            y = 502 + index * 23
            end = origin + round(half * row["mean"] / limit)
            color = TEAL if row["mean"] >= 0 else RED
            view.text_in(AGENTS[row["agent"]], (54, y - 3, 142, 20), "small", MUTED)
            pygame.draw.line(view.surface, color, (origin, y + 7), (end, y + 7), 9)
            if row["reward_sd"] is not None:
                width = round(half * row["reward_sd"] / limit)
                pygame.draw.line(view.surface, AMBER, (end - width, y + 7), (end + width, y + 7), 2)
                for x in (end - width, end + width):
                    pygame.draw.line(view.surface, AMBER, (x, y + 2), (x, y + 12))


def mean_and_spread(value, sd, *, percent=False, digits=3, signed=False):
    if percent:
        average = f"{display_number(100 * value, 1)}%"
        variation = f"{display_number(100 * sd, 1)} pp" if sd is not None else ""
    else:
        average = display_number(value, digits, signed=signed)
        variation = display_number(sd, digits) if sd is not None else ""
    return (average, f"± {variation}") if variation else average
