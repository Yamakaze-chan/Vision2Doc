"""Conservative, geometry-only recognition of substantial two-column text bands.

This does not infer a column from a short address/signature or a single pair
of aligned text lines. Full-width items are barriers. Ambiguous cases remain
in the ordinary page flow.
"""
from dataclasses import dataclass
from statistics import median

from .document_structure import plain_line


@dataclass
class ColumnBand:
    left: list
    right: list
    gutter: float
    score: float

    @property
    def items(self):
        return self.left + self.right

    @property
    def bbox(self):
        return [min(i.bbox[0] for i in self.items),
                min(i.bbox[1] for i in self.items),
                max(i.bbox[2] for i in self.items),
                max(i.bbox[3] for i in self.items)]


def find_column_bands(items, width, height):
    if width <= 0 or height <= 0:
        return []
    rows = [i for i in items if plain_line(i)]
    if len(rows) < 8:
        return []
    typical = median(max(1, i.bbox[3] - i.bbox[1]) for i in rows)
    gap_limit = max(typical * 2.7, height * .045)
    ordered = sorted(items, key=lambda i: (i.bbox[1], i.bbox[0]))
    candidates = []
    for fraction in range(35, 66, 2):
        split = width * fraction / 100
        pad = width * .009
        groups = []
        left, right, bottom = [], [], None

        def flush():
            nonlocal left, right, bottom
            if left and right:
                groups.append((left, right))
            left, right, bottom = [], [], None

        for item in ordered:
            x1, y1, x2, y2 = item.bbox
            # Real tables, full-width blocks, and unknown items are separators.
            if item.kind not in {"line", "image"} or (x2 > split-pad and x1 < split+pad):
                flush()
                continue
            if bottom is not None and y1 - bottom > gap_limit:
                flush()
            (left if x2 <= split-pad else right).append(item)
            bottom = max(y2, bottom if bottom is not None else y2)
        flush()

        for a,b in groups:
            texts = [[i for i in side if plain_line(i)] for side in (a,b)]
            if min(map(len,texts)) < 4:
                continue
            # Need repeated broad text lines per lane, not a series of tiny
            # values, labels, equations, short list entries or a two-cell header.
            wide = [[i for i in side if i.bbox[2]-i.bbox[0] >= width*.20] for side in texts]
            if min(map(len,wide)) < 3:
                continue
            starts=[min(i.bbox[1] for i in side) for side in texts]
            ends=[max(i.bbox[3] for i in side) for side in texts]
            overlap=min(ends)-max(starts)
            shorter=min(e-s for s,e in zip(starts,ends))
            if overlap < max(height*.11, typical*4, shorter*.60):
                continue
            edges=max(i.bbox[2] for i in a),min(i.bbox[0] for i in b)
            if edges[1]-edges[0] < width*.025:
                continue
            # A full-width element overlapping this band vertically makes
            # its reconstruction ambiguous: don't move that element in flow.
            y1,y2=min(i.bbox[1] for i in a+b),max(i.bbox[3] for i in a+b)
            members={id(i) for i in a+b}
            if any(id(i) not in members and min(i.bbox[3],y2)-max(i.bbox[1],y1)>typical*.30
                   for i in ordered):
                continue
            # Avoid a false lane split when both sides are aligned like a
            # short header or form and all text is concentrated on one end.
            score=len(a)+len(b)+overlap/max(1,typical)
            candidates.append(ColumnBand(a,b,(edges[0]+edges[1])/2,score))

    # A number of trial split positions may produce the same band. Keep the
    # strongest disjoint bands only, and keep their page order.
    chosen=[]; used=set()
    for band in sorted(candidates,key=lambda c:c.score,reverse=True):
        ids={id(i) for i in band.items}
        if used & ids:
            continue
        chosen.append(band)
        used.update(ids)
    return sorted(chosen,key=lambda c:c.bbox[1])
