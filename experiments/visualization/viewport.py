import pygame


SIZE = (1056, 680)
MIN_WINDOW = (960, 600)
HEADER_END = 82
FOOTER_START = 612


def viewport(window_size):
    width, height = window_size
    scale = min(width / SIZE[0], height / SIZE[1])
    rect = pygame.Rect(0, 0, max(1, round(SIZE[0] * scale)), max(1, round(SIZE[1] * scale)))
    rect.center = width // 2, height // 2
    return rect


def logical_position(point, rect, size=SIZE):
    if not rect.collidepoint(point):
        return -1, -1
    return ((point[0] - rect.x) * size[0] // rect.width,
            (point[1] - rect.y) * size[1] // rect.height)


class WindowViewport:
    """Keep navigation and controls visible when the content needs vertical scrolling."""

    def __init__(self, window_size, scroll=0):
        width, height = window_size
        self.rect = viewport(window_size)
        self.size = SIZE
        if width < SIZE[0] and self.rect.width < width and height >= MIN_WINDOW[1]:
            fitted_height = min(SIZE[1], round(height * SIZE[0] / width))
            self.size = (SIZE[0], fitted_height)
            self.rect = pygame.Rect(0, 0, width, height)
        self.max_scroll = SIZE[1] - self.size[1]
        self.scroll = min(max(scroll, 0), self.max_scroll)
        self.footer = FOOTER_START - self.max_scroll

    def position(self, point):
        x, y = logical_position(point, self.rect, self.size)
        if y >= self.footer:
            return x, y + self.max_scroll
        if y >= HEADER_END:
            return x, y + self.scroll
        return x, y

    def screen_position(self, point):
        x, y = point
        if HEADER_END <= y < FOOTER_START:
            y -= self.scroll
            if not HEADER_END <= y < self.footer:
                return None
        elif y >= FOOTER_START:
            y -= self.max_scroll
        return (self.rect.x + (x * self.rect.width + self.size[0] - 1) // self.size[0],
                self.rect.y + (y * self.rect.height + self.size[1] - 1) // self.size[1])

    def scrollbar(self):
        if not self.max_scroll:
            return None
        track = pygame.Rect(SIZE[0] - 20, HEADER_END + 5, 8, self.footer - HEADER_END - 10)
        thumb = track.copy()
        ratio = (self.footer - HEADER_END) / (FOOTER_START - HEADER_END)
        thumb.height = min(track.height - 1, max(24, round(track.height * ratio)))
        thumb.y += round(self.scroll / self.max_scroll * (track.height - thumb.height))
        return track, thumb

    def scrollbar_grab(self, point):
        geometry = self.scrollbar()
        if geometry is None:
            return None
        track, thumb = geometry
        x, y = logical_position(point, self.rect, self.size)
        if not track.inflate(16, 0).collidepoint(x, y):
            return None
        return y - thumb.y if thumb.top <= y < thumb.bottom else thumb.height // 2

    def scrollbar_offset(self, y, grab):
        track, thumb = self.scrollbar()
        logical_y = (y - self.rect.y) * self.size[1] / self.rect.height
        part = (logical_y - track.top - grab) / (track.height - thumb.height)
        return round(min(max(part, 0), 1) * self.max_scroll)

    def image(self, canvas):
        if self.max_scroll:
            image = pygame.Surface(self.size)
            sections = ((0, 0, HEADER_END), (HEADER_END, HEADER_END + self.scroll, self.footer - HEADER_END),
                        (self.footer, FOOTER_START, SIZE[1] - FOOTER_START))
            for dest, start, height in sections:
                image.blit(canvas, (0, dest), (0, start, SIZE[0], height))
            track, thumb = self.scrollbar()
            pygame.draw.rect(image, "#35414a", track, border_radius=3)
            pygame.draw.rect(image, "#758992", thumb, border_radius=3)
        else:
            image = canvas
        return pygame.transform.smoothscale(image, self.rect.size) if self.rect.size != image.get_size() else image


class Display:
    def __init__(self):
        self.window_size = SIZE
        self.fullscreen = False
        self.scroll = 0
        self.scrollbar_grab = None
        pygame.display.set_mode(self.window_size, pygame.RESIZABLE)

    def resize(self, width, height):
        self.scrollbar_grab = None
        if self.fullscreen:
            return
        self.window_size = (max(width, MIN_WINDOW[0]), max(height, MIN_WINDOW[1]))
        if self.window_size != (width, height):
            pygame.display.set_mode(self.window_size, pygame.RESIZABLE)

    def toggle_fullscreen(self):
        self.scrollbar_grab = None
        if self.fullscreen:
            pygame.display.set_mode(self.window_size, pygame.RESIZABLE)
        else:
            self.window_size = pygame.display.get_window_size()
            pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
        self.fullscreen = not self.fullscreen

    def position(self, point):
        return self.layout().position(point)

    def layout(self):
        return WindowViewport(pygame.display.get_window_size(), self.scroll)

    def scroll_content(self, change):
        layout = self.layout()
        self.scroll = min(max(layout.scroll + change, 0), layout.max_scroll)

    def scrollbar_event(self, event):
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            layout = self.layout()
            self.scrollbar_grab = layout.scrollbar_grab(event.pos)
            if self.scrollbar_grab is not None:
                self.scroll = layout.scrollbar_offset(event.pos[1], self.scrollbar_grab)
                return True
        elif self.scrollbar_grab is not None:
            if event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                self.scrollbar_grab = None
                return True
            if event.type == pygame.WINDOWFOCUSLOST:
                self.scrollbar_grab = None
            if event.type == pygame.MOUSEMOTION:
                layout = self.layout()
                self.scroll = layout.scrollbar_offset(event.pos[1], self.scrollbar_grab)
                return True
        return False

    def present(self, canvas):
        screen = pygame.display.get_surface()
        layout = WindowViewport(screen.get_size(), self.scroll)
        screen.fill("#101519")
        screen.blit(layout.image(canvas), layout.rect.topleft)
        pygame.display.flip()
