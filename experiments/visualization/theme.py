from quality_env import ACCEPT, INSPECT, REJECT


BACKGROUND = "#14191e"
PANEL = "#20272e"
INSET = "#192025"
BORDER = "#35414a"
TEXT = "#f2f5f7"
MUTED = "#b3c0c8"
TEAL = "#84e1ce"
GREEN = "#9bdbab"
AMBER = "#f2c07b"
RED = "#ff9b94"
ACTION_LABELS = {ACCEPT: "Akceptacja", REJECT: "Odrzucenie", INSPECT: "Inspekcja"}
RISK_LABELS = {"L": ("L · niskie", TEAL), "M": ("M · średnie", AMBER), "H": ("H · wysokie", RED)}
SCAN_LABELS = {
    None: ("Oczekuje na inspekcję", MUTED),
    "+": ("+ Wykryto wadę", RED),
    "-": ("− Bez wskazania wady", TEAL),
}
OUTCOME_COLORS = {"TP": GREEN, "TN": GREEN, "FP": AMBER, "FN": RED, None: MUTED}


def format_q(value):
    return "—" if value is None else f"{value:+.2f}".replace(".", ",")


def reward_color(value):
    return TEAL if value > 0 else RED if value < 0 else MUTED


def decision_detail(decision):
    if decision.action == INSPECT:
        return SCAN_LABELS[decision.detailed_scan][0]
    if decision.outcome in ("TP", "TN"):
        return f"Trafna decyzja · {decision.outcome}"
    return f"Błędna decyzja · {decision.outcome}"
