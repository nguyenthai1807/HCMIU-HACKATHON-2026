"""visualizer.py — Vẽ lời giải ra SVG. Trục y của đề hướng LÊN, của SVG hướng XUỐNG,
nên toàn bộ hình được bọc trong <g transform="translate(0,W) scale(1,-1)"> để lật trục y."""
import colorsys
from xml.sax.saxutils import escape


def _color(i, n):
    r, g, b = colorsys.hsv_to_rgb((i / max(n, 1)) % 1.0, 0.45, 0.95)
    return f"#{int(r * 255):02x}{int(g * 255):02x}{int(b * 255):02x}"


def write_svg(problem, solution, path, title="", px_width=1800):
    L, W = problem["L"], problem["W"]
    ids = [p["id"] for p in problem["pieces"]]
    color = {pid: _color(i, len(ids)) for i, pid in enumerate(ids)}
    radius = {p["id"]: p.get("radius") for p in problem["pieces"]}
    stroke = L / px_width * 0.8
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 {-40} {L} {W + 40}" '
           f'width="{px_width}" height="{px_width * (W + 40) / L:.0f}">',
           f'<text x="5" y="-12" font-size="28" font-family="sans-serif">{escape(title)}</text>',
           f'<g transform="translate(0,{W}) scale(1,-1)">',
           f'<rect x="0" y="0" width="{L}" height="{W}" fill="#fafafa" stroke="#333" stroke-width="{stroke * 2}"/>']
    for pl in solution["placements"]:
        pid = pl["piece_id"]
        tip = escape(f"set {pl['set_id']} - {pid}")
        if "center" in pl:
            cx, cy = pl["center"]
            out.append(f'<circle cx="{cx}" cy="{cy}" r="{radius[pid]}" fill="{color[pid]}" '
                       f'stroke="#222" stroke-width="{stroke}"><title>{tip}</title></circle>')
        else:
            pts = " ".join(f"{x:.4f},{y:.4f}" for x, y in pl["vertices"])
            out.append(f'<polygon points="{pts}" fill="{color[pid]}" stroke="#222" '
                       f'stroke-width="{stroke}"><title>{tip}</title></polygon>')
    out += ["</g>", "</svg>"]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out))
