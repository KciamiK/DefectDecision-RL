from itertools import accumulate

import pygame

from .theme import BORDER, INSET, MUTED, TEXT


def draw_table(view, bounds, columns, rows, *, row_height, primary="small", secondary="small"):
    """Draw rows inside explicit cells. Each cell has one value or a value and a second line."""
    headers = [label for label, _, _ in columns]
    edges = list(accumulate((width for _, width, _ in columns), initial=bounds.left))
    if edges[-1] != bounds.right:
        raise ValueError("Szerokości kolumn muszą wypełniać tabelę.")
    header_height = 27
    if header_height + len(rows) * row_height > bounds.height:
        raise ValueError("Wiersze wykraczają poza tabelę.")
    pygame.draw.rect(view.surface, INSET, (bounds.left, bounds.top, bounds.width, header_height), border_radius=5)
    for index, row in enumerate(rows):
        y = bounds.top + header_height + index * row_height
        if index % 2 == 0:
            pygame.draw.rect(view.surface, INSET, (bounds.left, y, bounds.width, row_height), border_radius=5)
        pygame.draw.line(view.surface, BORDER, (bounds.left, y), (bounds.right - 1, y))
        for column_index, ((_, _, numeric), (value, color)) in enumerate(zip(columns, row, strict=True)):
            cell = pygame.Rect(edges[column_index] + 8, y + 2, edges[column_index + 1] - edges[column_index] - 16,
                               row_height - 4)
            align = "right" if numeric else "left"
            if isinstance(value, tuple):
                top, bottom = value
                first = pygame.Rect(cell.x, cell.y, cell.width, cell.height // 2)
                second = pygame.Rect(cell.x, first.bottom, cell.width, cell.bottom - first.bottom)
                view.text_in(top, first, primary, color or TEXT, align=align)
                view.text_in(bottom, second, secondary, MUTED, align=align)
            else:
                view.text_in(value, cell, primary, color or TEXT, align=align)
    for index, heading in enumerate(headers):
        cell = pygame.Rect(edges[index] + 8, bounds.top, edges[index + 1] - edges[index] - 16, header_height)
        view.text_in(heading, cell, "small", MUTED, align="right" if columns[index][2] else "left")


def display_number(value, decimals=0, *, signed=False):
    sign = "+" if signed else ""
    return format(value, f"{sign},.{decimals}f").translate(str.maketrans({",": "\u202f", ".": ","}))
