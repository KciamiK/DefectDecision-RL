import math
import random
from collections import OrderedDict

import pygame


class PlateRenderer:
    def __init__(self):
        self.batch = None
        self.cache = OrderedDict()

    def surface(self, batch, plate):
        if self.batch != batch:
            self.batch = batch
            self.cache.clear()
        key = (plate.number, plate.scratches, plate.cracks, plate.hole_errors, plate.corrosion)
        if key not in self.cache:
            self.cache[key] = render_plate(plate, seed=f"{batch}:{plate.number}")
            if len(self.cache) > 12:
                self.cache.popitem(last=False)
        else:
            self.cache.move_to_end(key)
        return self.cache[key]


def render_plate(plate, seed):
    rng = random.Random(seed)
    surface = pygame.Surface((502, 176), pygame.SRCALPHA)
    body = pygame.Rect(4, 2, 494, 165)
    pygame.draw.rect(surface, (6, 12, 17, 180), body.move(0, 6), border_radius=18)
    pygame.draw.rect(surface, "#6e808a", body, border_radius=17)
    metal = body.inflate(-6, -6)
    pygame.draw.rect(surface, "#91a1ac", metal, border_radius=14)
    for y in range(metal.top + 10, metal.bottom - 9):
        glow = 15 * math.sin(y / 54) + 10 * math.exp(-((y - 38) / 17) ** 2)
        gray = round(127 + glow + rng.randint(-7, 7))
        pygame.draw.line(surface, (gray, gray + 11, gray + 18), (metal.left + 5, y), (metal.right - 6, y))
    pygame.draw.rect(surface, "#c6d1d7", metal, width=2, border_radius=14)
    for index, (x, y) in enumerate(((45, 37), (457, 37), (45, 130), (457, 130))):
        malformed = index < plate.hole_errors
        center = (x + rng.choice((-5, 5)), y + rng.choice((-4, 4))) if malformed else (x, y)
        radius = rng.randint(14, 19) if malformed else 13
        pygame.draw.circle(surface, "#875925" if malformed else "#cfdbdf", center, radius + 3)
        pygame.draw.circle(surface, "#42545f", center, radius + 1)
        pygame.draw.circle(surface, "#141f25", center, radius - 1)

    for anchor in (98, 222, 318)[:plate.scratches]:
        x, y = anchor + rng.randint(-12, 12), rng.randint(40, 124)
        end = (x + rng.randint(33, 80), y + rng.choice((-1, 1)) * rng.randint(9, 25))
        pygame.draw.aaline(surface, "#4e616d", (x, y), end)
        pygame.draw.aaline(surface, "#ced9df", (x, y + 1), (end[0], end[1] + 1))

    for anchor in (170, 286, 371)[:plate.cracks]:
        x, y = anchor + rng.randint(-20, 20), rng.randint(18, 83)
        points = [(x, y)]
        for _ in range(5):
            x += rng.randint(-13, 13)
            y += rng.randint(5, 12)
            points.append((x, y))
        pygame.draw.lines(surface, "#36444e", False, points, 2)
        for bx, by in points[2:4]:
            pygame.draw.aaline(surface, "#36444e", (bx, by), (bx + rng.randint(7, 23), by - rng.randint(4, 12)))

    for anchor in (388, 241, 130)[:plate.corrosion]:
        x, y = anchor + rng.randint(-18, 18), rng.randint(37, 125)
        points = []
        for index in range(14):
            angle = index * math.tau / 14
            radius = rng.randint(9, 24)
            points.append((x + round(math.cos(angle) * radius), y + round(math.sin(angle) * radius * 0.7)))
        pygame.draw.polygon(surface, "#94613f", points)
        for _ in range(22):
            dx, dy = rng.randint(-12, 12), rng.randint(-8, 8)
            pygame.draw.circle(surface, rng.choice(("#bd9169", "#765039", "#ab7750")), (x + dx, y + dy), rng.randint(1, 2))
    return surface
