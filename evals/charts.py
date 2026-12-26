"""The charts of the README, as plain SVG."""

BLUE, ORANGE = "#257de0", "#f47230"
INK, SOFT, GRID = "#191919", "#666666", "#e4e4e4"
FONT = 'font-family="system-ui, -apple-system, Segoe UI, sans-serif"'


def text(x, y, words, size=13, color=INK, anchor="start", weight=400) -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{color}" '
        f'text-anchor="{anchor}" font-weight="{weight}">{words}</text>'
    )


def line(x1, y1, x2, y2, color=GRID, width=1.0) -> str:
    return (
        f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
        f'stroke="{color}" stroke-width="{width}"/>'
    )


def dot(x, y, color, r=5) -> str:
    return (
        f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{color}" stroke="#ffffff" '
        f'stroke-width="2"/>'
    )


def svg(width: int, height: int, label: str, parts: list[str]) -> str:
    head = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" aria-label="{label}" {FONT}>'
    )
    return "\n".join(
        [head, f'<rect width="{width}" height="{height}" fill="#ffffff"/>', *parts, "</svg>\n"]
    )


def double_lift(m: dict) -> str:
    """Where the two prices disagree, which one is near the claims?"""
    rows = m["market"]["france"]["double lift"]
    left, top, wide, high = 70, 84, 600, 270
    most = 50 * (int(max(r["seen, high"] for r in rows) / 50) + 1)
    step = wide / len(rows)

    def x(i: int) -> float:
        return left + step * (i + 0.5)

    def y(v: float) -> float:
        return top + high - v / most * high

    parts = [
        text(20, 30, "Where the two prices disagree, the claims are near LightGBM's", 17,
             weight=600),
        text(20, 50, "France, test policies in ten groups by the ratio of the two prices. Euros a "
             "year; bars: 95% interval.", 12, SOFT),
    ]  # fmt: skip
    for v in range(0, most + 1, 50):
        parts += [
            line(left, y(v), left + wide, y(v)),
            text(left - 8, y(v) + 4, f"€{v}", 12, SOFT, "end"),
        ]
    for i, r in enumerate(rows):
        parts += [
            text(x(i), top + high + 18, f"{r['ratio']:.2f}", 12, SOFT, "middle"),
            line(x(i), y(r["seen, low"]), x(i), y(r["seen, high"]), SOFT, 1.5),
        ]
    for name, color in (("glm", ORANGE), ("boosting", BLUE)):
        path = " ".join(f"{x(i):.1f},{y(r[name]):.1f}" for i, r in enumerate(rows))
        parts.append(
            f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="2" '
            f'stroke-linejoin="round" stroke-linecap="round"/>'
        )
    parts += [dot(x(i), y(r["seen"]), INK) for i, r in enumerate(rows)]
    parts.append(
        text(left + wide / 2, top + high + 40, "LightGBM's price divided by the GLM's", 12, SOFT,
             "middle")
    )  # fmt: skip
    low = top + high + 66
    for at, name, color in ((left, "LightGBM asks", BLUE), (left + 150, "GLM asks", ORANGE)):
        parts += [line(at, low - 4, at + 18, low - 4, color, 2), text(at + 26, low, name)]
    parts += [dot(left + 276, low - 4, INK), text(left + 290, low, "claims, seen")]
    return svg(720, low + 18, "Double lift chart of LightGBM and the GLM in France", parts)


def market(m: dict) -> str:
    """What each of two insurers earns or loses when every customer takes the cheaper offer."""
    rows = [
        ("France", "LightGBM against GLM", "boosting against glm", BLUE),
        ("", "GLM + correction against GLM", "glm + correction against glm", BLUE),
        ("", "GLM against GLM", "two GLMs", ORANGE),
        ("Belgium", "LightGBM against GLM", "boosting against glm", BLUE),
        ("", "GLM + correction against GLM", "glm + correction against glm", BLUE),
        ("", "GLM against GLM", "two GLMs", ORANGE),
    ]
    found, place = [], ""
    for where, name, key, color in rows:
        place = where.lower() or place
        found.append((where, name, m["market"][place][key]["0%"], color))
    ends = [d[s]["result"][k] for _, _, d, _ in found for s in d for k in ("low", "high")]
    low, high = min(ends), max(ends)
    left, wide, y = 240, 420, 92

    def x(v: float) -> float:
        return left + (v - low) / (high - low) * wide

    marks = []
    top = y - 8
    for where, name, d, color in found:
        if where:
            y += 14
            marks.append(text(20, y + 4, where, 13, weight=600))
            y += 22
        marks.append(text(left - 16, y + 11, name, 13, anchor="end"))
        for k, (side, c) in enumerate((("first", color), ("second", ORANGE))):
            r, at = d[side]["result"], y + 14 * k
            marks += [line(x(r["low"]), at, x(r["high"]), at, c, 2), dot(x(r["difference"]), at, c)]
        y += 46
    grid = []
    for t in range(-40, 41, 10):
        if low <= t <= high:
            grid += [
                line(x(t), top, x(t), y, SOFT if t == 0 else GRID),
                text(x(t), y + 18, f"{t:+d}" if t else "0", 12, SOFT, "middle"),
            ]
    foot = y + 48
    legend = [
        dot(left + 6, foot - 4, BLUE), text(left + 18, foot, "insurer with the new model"),
        dot(left + 216, foot - 4, ORANGE), text(left + 228, foot, "insurer with the GLM"),
    ]  # fmt: skip
    head = [
        text(20, 30, "Who is left with the losses?", 17, weight=600),
        text(20, 50, "Premiums minus claims when every customer takes the cheaper offer. Euros for "
             "each insured year of", 12, SOFT),
        text(20, 66, "the whole market, with 95% interval.", 12, SOFT),
    ]  # fmt: skip
    return svg(
        720, foot + 18, "Result of two insurers in one market", [*head, *grid, *marks, *legend]
    )


def draw(m: dict) -> dict[str, str]:
    return {"double-lift.svg": double_lift(m), "market.svg": market(m)}
