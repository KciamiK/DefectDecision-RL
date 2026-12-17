import pygame

from .theme import ACTION_LABELS, BORDER, INSET, MUTED, TEAL, decision_detail, format_q, reward_color


DETAILS_BUTTON = pygame.Rect(898, 408, 102, 27)
CLOSE_DETAILS = pygame.Rect(730, 127, 105, 31)


def observation_text(state):
    if state is None:
        return "Koniec partii"
    remaining, budget, risk, scan = state
    return f"Płytki {remaining} · budżet {budget} · ryzyko {risk} · skan szczegółowy {scan or '—'}"


def heuristic_rule(decision):
    _, _, risk, scan = decision.before
    if scan is not None:
        return f"Skan szczegółowy {scan} ma pierwszeństwo."
    if risk == "M" and len(decision.available) == 2:
        return "Średnie ryzyko i brak dostępnej inspekcji."
    return f"Decyzja wynika z kategorii ryzyka {risk}."


def draw_details(view, decision, mouse, strategy):
    shade = pygame.Surface(view.surface.get_size(), pygame.SRCALPHA)
    shade.fill((0, 0, 0, 165))
    view.surface.blit(shade, (0, 0))
    view.card((200, 109, 656, 444))
    view.text_in(f"Akcja {decision.number} · płytka #{decision.plate_number:02d}", (222, 122, 490, 38), "heading")
    view.small_button(CLOSE_DETAILS, "Zamknij", mouse)
    view.text("Obserwacja przed", (222, 171), "small", MUTED)
    view.text_in(observation_text(decision.before), (222, 188, 613, 29))
    heading = "Dostępne akcje i wartości Q przed krokiem" if decision.values else "Dostępne akcje przed krokiem"
    view.text(heading, (222, 223), "small", MUTED)

    values = dict(decision.values)
    best = max(values.values(), default=None)
    for index, action in enumerate(decision.available):
        x = 222 + index * 205
        chosen = action == decision.action
        highest = best is not None and values.get(action) == best
        view.card((x, 250, 195, 59), INSET, TEAL if highest else BORDER)
        label = ACTION_LABELS[action]
        value_label = f"Wybrana · {label.lower()}" if chosen else label
        view.text_in(value_label, (x + 10, 252, 175, 27), color=TEAL if chosen else MUTED)
        if values:
            view.text_in(format_q(values.get(action)), (x + 10, 278, 175, 28), "heading", TEAL if highest else MUTED)

    label = ACTION_LABELS[decision.action]
    if strategy == "Random":
        reason = f"Agent wylosował akcję „{label.lower()}” spośród dostępnych akcji."
    elif strategy == "Heuristic":
        reason = f"{label}. {heuristic_rule(decision)}"
    elif best is None:
        reason = f"Wybrana akcja: {label.lower()}."
    elif decision.q_value != best:
        reason = f"Wybrana akcja: {label.lower()}. Jej Q różni się od najwyższej oceny."
    elif sum(value == best for value in values.values()) > 1:
        reason = f"Agent wylosował akcję „{label.lower()}” spośród akcji o najwyższym Q."
    else:
        reason = f"Agent wybrał akcję „{label.lower()}”, bo miała najwyższe Q."
    view.text_in(reason, (222, 321, 613, 29))
    view.text_in(decision_detail(decision), (222, 350, 413, 28), "body", MUTED)
    view.text_in(f"Nagroda {decision.reward:+d} pkt", (650, 350, 185, 28), "body",
                 reward_color(decision.reward), align="right")
    view.text("Obserwacja po", (222, 390), "small", MUTED)
    view.text_in(observation_text(decision.after), (222, 408, 613, 29))
    pygame.draw.line(view.surface, BORDER, (222, 451), (835, 451))
    if values:
        view.text("Q szacuje skumulowaną zdyskontowaną nagrodę po wykonaniu akcji.", (222, 467), "small", MUTED)
        view.text("Prawdopodobieństwo wystąpienia wady to inna wielkość.", (222, 490), "small", MUTED)
        view.text("Ramka wskazuje najwyższe Q wśród dostępnych akcji.", (222, 513), "small", MUTED)


def draw_q_values(view, simulation):
    bounds = pygame.Rect(670, 285, 330, 110)
    view.text("Wartości Q", (bounds.left, 289), "heading")
    values = simulation.available_q_values()
    if not values:
        message = "Brak kolejnej akcji w tej partii." if simulation.state is None else "Ta strategia nie używa wartości Q."
        view.text(message, (bounds.left, 334), color=MUTED)
        return

    best = max(values.values())
    peak = max(abs(value) for value in values.values()) or 1
    tied = sum(value == best for value in values.values()) > 1
    view.text("Remis najwyższych Q" if tied else "Akcent · najwyższe Q", (bounds.right, 299), "tiny", TEAL, "topright")
    zero = 829
    pygame.draw.line(view.surface, BORDER, (zero, 321), (zero, 384))
    view.text("0", (zero, 380), "tiny", MUTED, "midtop")

    for index, (action, label) in enumerate(ACTION_LABELS.items()):
        y = 316 + index * 23
        value = values.get(action)
        highest = value == best
        color = TEAL if highest else MUTED
        view.text(label, (bounds.left, y), "small", color)
        if value is None:
            _, budget, _, scan = simulation.state
            reason = "Już wykonana" if scan is not None else "Brak budżetu" if budget == 0 else "Niedostępna"
            view.text(reason, (bounds.right, y), "small", MUTED, "topright")
            continue
        width = round(63 * value / peak)
        if width:
            pygame.draw.rect(view.surface, color, (zero + min(0, width), y + 5, abs(width), 8), border_radius=3)
        view.text_in(format_q(value), (901, y - 2, 99, 22), "small", color, align="right")
