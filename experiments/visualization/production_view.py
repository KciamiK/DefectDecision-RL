import pygame

from quality_env import ACCEPT, INSPECT

from .theme import ACTION_LABELS, AMBER, BORDER, INSET, MUTED, RED, TEAL, TEXT, reward_color


TRANSFER_END = 0.57
FIRST_QUEUE_SLOT = 185
CONTROL_SLOT = 280


def during_departure(transition, progress):
    return (transition is not None and transition.decision is not None
            and transition.decision.action != INSPECT and progress < TRANSFER_END)


def shown_plate(simulation, transition, progress):
    if during_departure(transition, progress):
        return transition.plate
    return simulation.plate


def queued_plates(simulation, transition, progress):
    env = simulation.env
    first = env.index if during_departure(transition, progress) else env.index + 1
    return env.plates[first:first + 3]


def draw_production(view, simulation, transition, progress):
    plate = shown_plate(simulation, transition, progress)
    batch = (simulation.seed, simulation.batch_number)
    view.surface.blit(view.plates.surface(batch, plate), (82, 244))
    draw_track(view, simulation, transition, progress)
    if transition is None:
        return

    decision = transition.decision
    if decision is None or decision.action == INSPECT or (progress >= TRANSFER_END and not simulation.env.done):
        scan_progress = ((progress - TRANSFER_END) / (1 - TRANSFER_END)
                         if decision is not None and decision.action != INSPECT else progress)
        scan_progress = min(max(scan_progress, 0), 1)
        x = 97 + round(469 * scan_progress)
        glow = pygame.Surface((26, 150), pygame.SRCALPHA)
        for column in range(26):
            alpha = max(0, 60 - 4 * abs(column - 12))
            pygame.draw.line(glow, (127, 235, 213, alpha), (column, 0), (column, 149))
        view.surface.blit(glow, (x - 12, 253))
        pygame.draw.line(view.surface, TEAL, (x, 253), (x, 403), width=2)


def draw_track(view, simulation, transition, progress):
    stats = simulation.stats
    view.card((56, 423, 554, 72), INSET)
    for label, x, width, color in (("Kolejka", 71, 132, MUTED), ("Kontrola", 225, 116, TEAL),
                                   (f"Przyjęte {stats.accepted}", 357, 122, TEAL),
                                   (f"Odrzucone {stats.rejected}", 496, 105, AMBER)):
        view.text_in(label, (x, 427, width, 25), "small", color)
    pygame.draw.line(view.surface, BORDER, (72, 473), (596, 473), width=2)
    for x in (216, 350, 488):
        pygame.draw.line(view.surface, BORDER, (x, 435), (x, 487))

    env = simulation.env
    queue = queued_plates(simulation, transition, progress)
    departing = during_departure(transition, progress)
    entering = (transition is not None and not env.done and not departing
                and (transition.decision is None or transition.decision.action != INSPECT))
    arrival = (progress if transition is not None and transition.decision is None else
               (progress - TRANSFER_END) / (1 - TRANSFER_END))
    # Podczas wjazdu pozostałe płytki przesuwają się po zwolnieniu pierwszego miejsca.
    shift = round(42 * (1 - arrival)) if entering else 0
    for index, plate in enumerate(queue):
        if entering and index == 2:
            break
        draw_token(view, FIRST_QUEUE_SLOT - index * 42 - shift, str(plate.number), MUTED)
    if transition is None:
        if not env.done:
            draw_token(view, CONTROL_SLOT, f"#{simulation.plate.number:02d}", TEAL)
        return

    decision = transition.decision
    if decision is None:
        x = round(FIRST_QUEUE_SLOT + (CONTROL_SLOT - FIRST_QUEUE_SLOT) * arrival)
        draw_token(view, x, f"#{transition.plate.number:02d}", TEAL)
    elif decision.action == INSPECT:
        draw_token(view, CONTROL_SLOT, f"#{decision.plate_number:02d}", TEAL)
    else:
        target = 430 if decision.action == ACCEPT else 551
        slide = min(1.0, progress / TRANSFER_END)
        x = round(CONTROL_SLOT + (target - CONTROL_SLOT) * slide)
        draw_token(view, x, f"#{decision.plate_number:02d}", TEAL if decision.action == ACCEPT else AMBER)
        if entering:
            x = round(FIRST_QUEUE_SLOT + (CONTROL_SLOT - FIRST_QUEUE_SLOT) * arrival)
            draw_token(view, x, f"#{simulation.plate.number:02d}", TEAL)


def draw_token(view, x, label, color):
    view.card((x - 19, 459, 38, 27), "#2c373e", color)
    view.text_in(label, (x - 18, 461, 36, 22), "tiny", TEXT, align="center")


def draw_action_status(view, transition, progress, done):
    decision = transition.decision
    if decision is None or (decision.action != INSPECT and progress >= TRANSFER_END and not done):
        view.text("Skan podstawowy w przygotowaniu", (670, 231), "body", TEAL)
    elif decision.action == INSPECT:
        view.text("Trwa inspekcja szczegółowa", (670, 231), "body", TEAL)
    if decision is not None and decision.action != INSPECT:
        offset = 26 if progress >= TRANSFER_END and not done else 0
        label = f"#{decision.plate_number:02d} · {ACTION_LABELS[decision.action]} · {decision.outcome}"
        view.text_in(label, (670, 228 + offset, 237, 25),
                     "body", RED if decision.outcome in ("FP", "FN") else TEAL)
        view.text_in(f"{decision.reward:+d} pkt", (913, 228 + offset, 87, 25), "body",
                     reward_color(decision.reward), align="right")
