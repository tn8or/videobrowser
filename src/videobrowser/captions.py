"""The text on a reel, and how it looks.

A caption stays the whole way through; a punchline, if there is one, comes
in under it after ``PUNCH_AT`` seconds. Below the middle by default: riders
are nearly always in the upper half of the picture with bare tarmac under
them, and the Reels / TikTok / Shorts buttons and post text start further
down. ``LOOKS`` are the lettering, ``GRADES`` the colours of the picture.

``CAPTIONS`` has suggestions per theme of ``reels.py``; ``reels --caption``
replaces them, and with ``reels --claude`` Claude writes new ones from the
clips (``writer.py``). A theme's reels take turns, so two reels in a series do
not say the same or look the same.

The suggestions must hold for any clip of their theme: the cameras look both
ways, so no "chasing" where the rider may just as well be chased, and no
jokes about crashes, which can be somebody else's.
"""

from __future__ import annotations

from dataclasses import dataclass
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


@dataclass(frozen=True)
class Look:
    """One kind of lettering. Colours are (r, g, b, a) of 0..1. With a *box*
    every line sits on its own plate, else the letters have an outline."""

    font: str
    size: int
    fill: tuple[float, float, float, float] = (1, 1, 1, 1)
    punch: tuple[float, float, float, float] = (1, 1, 1, 1)
    box: tuple[float, float, float, float] | None = None
    italic: bool = False
    upper: bool = False


WHITE, BLACK, YELLOW = (1, 1, 1, 1), (0.07, 0.07, 0.07, 1), (1, 0.84, 0.1, 1)
LOOKS: dict[str, Look] = {
    "outline": Look("Arial", 72, WHITE, YELLOW),
    "label": Look("Segoe UI", 64, BLACK, BLACK, box=(1, 1, 1, 0.95)),
    "loud": Look("Impact", 92, WHITE, YELLOW, upper=True),
    "story": Look("Georgia", 68, WHITE, WHITE, italic=True),
    "typed": Look("Courier New", 60, WHITE, YELLOW, box=(0.07, 0.07, 0.07, 0.85)),
}
# ffmpeg filters on the picture, under the text.
GRADES: dict[str, str] = {
    "natural": "",
    "vivid": "eq=contrast=1.08:saturation=1.35",
    "warm": "colorbalance=rs=.06:gs=.01:bs=-.06:rm=.05:bm=-.05,eq=saturation=1.1",
    "cold": "colorbalance=rs=-.05:bs=.06:rm=-.04:bm=.04,eq=contrast=1.06:saturation=.85",
    "mono": "hue=s=0,eq=contrast=1.15",
}
PLACES = ("low", "high")
PUNCH_AT = 3.0

MAX_WIDTH = WIDTH - 2 * 120  # the buttons sit along the right edge
# Clear of the app's own account name and post text, and of its top bar.
BOTTOM = 1480
TOP = 270
MAX_LINES = 5
MIN_SIZE = 36
LINE = 1.22


@dataclass
class Text:
    """What a reel says and how it looks. *post*: the text to post it with."""

    caption: str = ""
    punchline: str = ""
    look: str = "outline"
    place: str = "low"
    grade: str = "natural"
    post: str = ""


def text_for(theme: str, i: int, own: list[str] | None = None) -> Text:
    """The text of a theme's *i*-th reel (from 0). The looks go on turning
    from one theme to the next."""
    texts = own or CAPTIONS.get(theme, ())
    turn = i + (list(CAPTIONS).index(theme) if theme in CAPTIONS else 0)
    return Text(texts[i % len(texts)] if texts else "", look=list(LOOKS)[turn % len(LOOKS)])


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


def draw(text: Text, dest: Path, punched: bool = True) -> Path:
    """*text* as a see-through 1080x1920 .png to lay over the picture. Not
    *punched*: the punchline left out, the caption where it will stay."""
    import cairo

    look = LOOKS[text.look]
    parts = [p.upper() if look.upper else p for p in (text.caption, text.punchline)]
    surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, WIDTH, HEIGHT)
    ctx = cairo.Context(surface)
    ctx.select_font_face(
        look.font, cairo.FONT_SLANT_ITALIC if look.italic else cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD,
    )

    def width(line: str) -> float:
        return ctx.text_extents(line).x_advance

    for size in range(look.size, MIN_SIZE - 1, -4):
        ctx.set_font_size(size)
        first, second = (wrap(p, width, MAX_WIDTH) if p else [] for p in parts)
        lines = first + second
        if len(lines) <= MAX_LINES + bool(second) and all(width(line) <= MAX_WIDTH for line in lines):
            break
    step = size * (1.42 if look.box else LINE)
    gap = size * 0.35 if second else 0
    height = size + step * (len(lines) - 1) + gap
    top = TOP if text.place == "high" else BOTTOM - height
    ctx.set_line_join(cairo.LINE_JOIN_ROUND)
    for i, line in enumerate(lines):
        late = i >= len(first)
        if late and not punched:
            break
        x, y = (WIDTH - width(line)) / 2, top + size + i * step + (gap if late else 0)
        if look.box:
            ctx.set_source_rgba(*look.box)
            ctx.rectangle(x - size * 0.3, y - size * 1.02, width(line) + size * 0.6, size * 1.38)
            ctx.fill()
        ctx.move_to(x, y)
        ctx.text_path(line)
        if not look.box:
            ctx.set_source_rgba(0, 0, 0, 0.9)
            ctx.set_line_width(size * 0.2)
            ctx.stroke_preserve()
        ctx.set_source_rgba(*(look.punch if late else look.fill))
        ctx.fill()
    surface.write_to_png(str(dest))
    return dest
