"""Render the README figure as an offline, inspectable SVG."""

import argparse
import html
import json
from math import sin, cos, hypot, ceil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CAPTION = [
    "Three bends in three scrolls",
    "The ring marks one step along a fiber. The plot below measures how far that step strays from a straight line between its endpoints.",
    "Distance to the shortcut, µm",
    "At the midpoint",
    "Start",
    "End",
    "Position along the flat step",
    "ATLAS-30K, Qualzz20. The grid shows surface geometry. The three plots use the same scale.",
    "Each patch ranks fifth among the ten tested for its scroll. The step shown has the lower median midpoint error on that patch.",
]
EXAMPLES = ("PHerc0125", "PHercParis4", "PHerc0332")


def plate(name):
    s = (ROOT / "docs/plates" / (name + ".js")).read_text(encoding="utf-8")
    p = json.loads(s.split("=", 1)[1].removesuffix(";\n"))
    if p["scroll"] != name:
        raise ValueError("Wrong plate")
    return p


def project(points):
    for i in range(0, len(points), 5):
        x, y, z = points[i + 2 : i + 5]
        yield (
            (x * cos(-0.28) - y * sin(-0.28)) / 100,
            ((x * sin(-0.28) + y * cos(-0.28)) * cos(0.86) - z * sin(0.86)) / 100,
        )


def path(points):
    return "M" + "L".join(f"{x:.2f},{y:.2f}" for x, y in points)


def text(x, y, s, size=16, color="#183a35", align="start", font="Arial, sans-serif"):
    return f'<text x="{x}" y="{y}" font-family="{font}" font-size="{size}" fill="{color}" text-anchor="{align}">{html.escape(str(s))}</text>'


def figure():
    w = 1320
    paper = "#f8f6ee"
    ink = "#103633"
    accent = "#a43919"
    data = [plate(n) for n in EXAMPLES]
    limit = ceil(2 * max(max(a["examples"][1]["profile"]) for a in data)) * 0.5
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1320" height="764" viewBox="0 0 1320 764" role="img" aria-labelledby="title desc">',
        '<title id="title">' + html.escape(CAPTION[0]) + "</title>",
        '<desc id="desc">' + html.escape(CAPTION[1] + " " + CAPTION[8]) + "</desc>",
        "<metadata>"
        + html.escape(
            "\n".join(
                (ROOT / n).read_text(encoding="utf-8")
                for n in ("NOTICE.txt", "LICENSE", "ATLAS-LICENSE.txt")
            )
        )
        + "</metadata>",
        f'<rect width="{w}" height="764" fill="{paper}"/>',
        text(38, 54, CAPTION[0], 38, font="Georgia, serif"),
        text(38, 90, CAPTION[1], 18),
        f'<rect x="20" y="118" width="{w - 40}" height="292" rx="5" fill="#0d302e"/>',
    ]
    for j, p in enumerate(data):
        item = p["examples"][1]
        mid = 236 + 424 * j
        parts.append(text(mid, 154, p["scroll"], 21, "#f7f6e9", "middle", "monospace"))
        if j:
            parts.append(f'<path d="M{mid - 212} 140V390" stroke="#44635d"/>')
        mesh = [list(project(row)) for row in p["mesh"]]
        traces = [list(project(row["path"])) for row in p["lines"]]
        marker = list(project(item["mark"]))
        x, y = zip(*(point for group in mesh + traces for point in group))
        x0, x1, y0, y1 = min(x), max(x), min(y), max(y)
        s = min(368 / (x1 - x0), 195 / (y1 - y0))

        def screen(line):
            return [
                (mid + (u - 0.5 * (x0 + x1)) * s, 282 + (v - 0.5 * (y0 + y1)) * s)
                for u, v in line
            ]

        def ink_path(q, c, width, alpha=1):
            d = path(screen(q))
            return f'<path d="{d}" fill="none" stroke="{c}" stroke-width="{width}" stroke-linejoin="round" stroke-linecap="round" opacity="{alpha}"/>'

        for q in mesh:
            parts.append(ink_path(q, "#96c7b9", 0.72, 0.72))
        for q in traces:
            parts.append(ink_path(q, "#0d302e", 4.5))
        for q in traces:
            parts.append(ink_path(q, "#ffab67", 2.3))
        point = screen(marker)
        (a, b), (u, v) = point[0], point[-1]
        radius = max(11, hypot(a - u, b - v) * 0.5 + 6)
        parts.append(ink_path(marker, paper, 3))
        parts.append(
            f'<circle cx="{(u + a) / 2:.2f}" cy="{(v + b) / 2:.2f}" r="{radius:.2f}" fill="none" stroke="{paper}" stroke-width="1.8"/>'
        )
        left = mid - 163
        right = mid + 181
        top, end = 479, 602

        def xx(t):
            return left + (right - left) * t * 0.01

        def yy(d):
            return end - (end - top) * d / limit

        parts.append(text(left, 448, CAPTION[2], 17))
        for t in (0, 0.5, 1):
            label = limit * t
            y = yy(label)
            parts.append(f'<path d="M{left} {y}H{right}" stroke="#aebfb7"/>')
            parts.append(text(left - 9, y + 5, f"{label:g}", 14, ink, "end"))
        pts = [(xx(i), yy(val)) for i, val in enumerate(item["profile"])]
        d = path(pts)
        parts.append(
            f'<path d="{d}" stroke="{accent}" stroke-width="2.6" fill="none" stroke-linejoin="round"/>'
        )
        parts.append(
            f'<path d="M{xx(50)} {top}V{end}" stroke="#795444" stroke-dasharray="4 5"/>'
        )
        parts.append(
            f'<circle cx="{xx(50)}" cy="{yy(item["miss_um"]):.2f}" r="5" fill="{accent}"/>'
        )
        parts.extend(
            (
                text(left, 626, CAPTION[4], 15),
                text(right, 626, CAPTION[5], 15, ink, "end"),
                text(
                    xx(50),
                    652,
                    CAPTION[3] + f": {item['miss_um']:.3f} µm",
                    18,
                    accent,
                    "middle",
                ),
            )
        )
    parts.extend(
        (
            '<path d="M38 684H1282" stroke="#bcc7bc"/>',
            text(38, 715, CAPTION[7], 16),
            text(38, 741, CAPTION[8], 16),
            "</svg>",
        )
    )
    return "\n".join(parts) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    destination = parser.parse_args().output
    content = figure()
    with destination.open("x", encoding="utf-8") as f:
        f.write(content)
