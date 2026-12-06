import csv

import numpy as np


def write_csv(path, headings, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(headings)
        writer.writerows(rows)


def svg_plot(path, panels, minimum_loads=(0.95, 0.92),
             axis_labels=("Нагрузка λ / λ₀",) * 2, maximum_loads=(1.03, 1.03),
             y_decimals=(3, 3)):
    colors = ("#173f70", "#067868", "#a04621", "#70347d", "#393939")
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1140" height="480" viewBox="0 0 1140 480">',
        '<rect width="1140" height="480" fill="white"/>',
        '<g font-family="Arial,sans-serif" fill="#192d3f">',
    ]
    for panel_index, (title, xlabel, series) in enumerate(panels):
        left, top, width, height = 68 + 570 * panel_index, 74, 458, 290
        all_points = np.concatenate([xy for _, xy, _ in series])
        lower = minimum_loads[panel_index]
        upper = maximum_loads[panel_index]
        yrange = np.ptp(all_points[:, 1])
        mins = np.array([0, lower if lower is not None else all_points[:, 1].min() - 0.08 * yrange])
        maxs = np.array([all_points[:, 0].max() * 1.07,
                         upper if upper is not None else all_points[:, 1].max() + 0.08 * yrange])
        svg.append(
            f'<clipPath id="plot-{panel_index}"><rect x="{left - 1}" y="{top}" '
            f'width="{width + 2}" height="{height}"/></clipPath>'
        )

        def coords(xy):
            x, y = (np.array(xy) - mins) / (maxs - mins)
            return left + width * x, top + height * (1 - y)

        svg.append(f'<text x="{left}" y="29" font-size="18" font-weight="bold">{title}</text>')
        svg.append(f'<text x="{left}" y="54" font-size="13">{axis_labels[panel_index]}</text>')
        for fraction in np.linspace(0, 1, 6):
            y = top + height * (1 - fraction)
            x = left + width * fraction
            xval, yval = mins + fraction * (maxs - mins)
            svg.append(f'<path d="M {left} {y}h {width} M {x} {top}v {height}" stroke="#dbe4eb"/>')
            svg.append(f'<text x="{left - 7}" y="{y + 4}" text-anchor="end" font-size="12">{yval:.{y_decimals[panel_index]}f}</text>')
            svg.append(f'<text x="{x}" y="{top + height + 18}" text-anchor="middle" font-size="12">{xval:.2f}</text>')
        for i, (name, xy, marker) in enumerate(series):
            color = colors[i]
            polyline = " ".join(f"{x:.2f},{y:.2f}" for x, y in map(coords, xy))
            svg.append(
                f'<polyline points="{polyline}" fill="none" stroke="{color}" '
                f'stroke-width="2.4" clip-path="url(#plot-{panel_index})"/>'
            )
            if marker is not None:
                x, y = coords(marker)
                svg.append(f'<circle cx="{x}" cy="{y}" r="5" fill="{color}" stroke="white" stroke-width="1.5"/>')
            svg.append(f'<text x="{left + (i % 2) * 233}" y="{425 + 20 * (i // 2)}" fill="{color}" font-size="13">{name}</text>')
        svg.append(f'<text x="{left + width / 2}" y="401" text-anchor="middle" font-size="13">{xlabel}</text>')
    path.write_text("\n".join(svg + ["</g></svg>"]), encoding="utf-8")
