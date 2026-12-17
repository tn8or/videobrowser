"""The text on a reel: one caption, the whole way through.

White bold letters with a dark outline, below the middle: riders are nearly
always in the upper half of the picture with bare tarmac under them, and the
Reels / TikTok / Shorts buttons and post text start further down. ``CAPTIONS`` has
suggestions per theme of ``reels.py``; ``reels --caption`` replaces them. A
theme's reels take turns, so two reels in a series do not say the same.

The suggestions must hold for any clip of their theme: the cameras look both
ways, so no "chasing" where the rider may just as well be chased, and no
jokes about crashes, which can be somebody else's.
"""

from __future__ import annotations

from pathlib import Path

from videobrowser.cuts import HEIGHT, WIDTH

CAPTIONS: dict[str, tuple[str, ...]] = {
    "bedste": ("Highlights. Carefully picked to look like I know what I'm doing.",),
    "overhalinger": (
        "Completely happy spending stupid amounts of money being a bit slower than average at my hobby",
        "Nobody remembers who won the track day. Mostly because nobody does.",
        "There's always someone faster. They're usually very polite about it.",
    ),
    "taet-paa": (
        "Personal space is more of a paddock thing",
        "Close company at silly speeds. Still the most relaxing day of the month.",
        "Nobody here is getting paid for this",
    ),
    "grupper": (
        "Everyone here has work on Monday",
        "Group therapy, but with tyre warmers",
        "My idea of a quiet day out with strangers",
    ),
    "kurver": (
        "Cheaper than therapy. (It isn't. Have you seen tyre prices?)",
        "All this effort to end up exactly where I started",
        "It always feels like more lean angle than the photos show",
    ),
    "styrt-og-skred": ("Not every lap goes to plan",),
    "blandet": (
        "Things I do instead of having savings",
        "No trophies. No prize money. Same again next month.",
        "A perfectly sensible way to spend a day off",
    ),
}

FONT = "Arial"
MAX_WIDTH = WIDTH - 2 * 120  # the buttons sit along the right edge
# Above the app's own account name and post text.
BOTTOM = 1480
MAX_LINES = 5
SIZES = range(72, 35, -4)
LINE = 1.22


def caption_for(theme: str, i: int, own: list[str] | None = None) -> str:
    """The caption of a theme's *i*-th reel (from 0), "" for none."""
    texts = own or CAPTIONS.get(theme, ())
    return texts[i % len(texts)] if texts else ""


def wrap(text: str, width, limit: float) -> list[str]:
    """*text* on as few lines as *limit* allows, evenly long. *width*
    measures a line. A word wider than the limit gets its own line."""

    def greedy(most: float) -> list[str]:
        lines: list[str] = []
        for word in text.split():
            if lines and width(f"{lines[-1]} {word}") <= most:
                lines[-1] += f" {word}"
            else:
                lines.append(word)
        return lines

    best = greedy(limit)
    # The narrowest block with as many lines: no single word left over.
    for step in range(19, 0, -1):
        lines = greedy(limit * step / 20)
        if len(lines) > len(best):
            break
        best = lines
    return best


def draw(text: str, dest: Path) -> Path:
    """*text* as a see-through 1080x1920 .png to lay over the picture."""
    import cairo

    surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, WIDTH, HEIGHT)
    ctx = cairo.Context(surface)
    ctx.select_font_face(FONT, cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)

    def width(line: str) -> float:
        return ctx.text_extents(line).x_advance

    for size in SIZES:
        ctx.set_font_size(size)
        lines = wrap(text, width, MAX_WIDTH)
        if len(lines) <= MAX_LINES and all(width(line) <= MAX_WIDTH for line in lines):
            break
    top = BOTTOM - size * (1 + LINE * (len(lines) - 1))
    ctx.set_line_join(cairo.LINE_JOIN_ROUND)
    for i, line in enumerate(lines):
        ctx.move_to((WIDTH - width(line)) / 2, top + size + i * size * LINE)
        ctx.text_path(line)
    ctx.set_source_rgba(0, 0, 0, 0.9)
    ctx.set_line_width(size * 0.2)
    ctx.stroke_preserve()
    ctx.set_source_rgb(1, 1, 1)
    ctx.fill()
    surface.write_to_png(str(dest))
    return dest
