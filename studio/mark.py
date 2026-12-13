from emblem import S, R, T, eight, E0, E1, subdiv
import numpy as np


def path(q, x, y, w, h, ox, oy, sw, sh):
    q = subdiv(q.astype(float), True, 2)
    xy = ((q - [ox, oy]) / [sw, sh]) * [w, h] + [x, y]
    return "M" + " ".join("{:.2f},{:.2f}".format(*pt) for pt in xy) + "Z"


print(
    '<svg aria-label="SRT8" role="img" class="srt" viewBox="0 0 430 66"><path fill="currentColor" d="'
    + "".join([path(s, 0, 0, 310, 54, 20, 30, 588, 90) for s in (S, R, T)])
    + '"/><path fill-rule="evenodd" fill="#ed3543" d="'
    + "".join([path(s, 307, 0, 121, 39, 650, 37, 200, 73) for s in (eight, E0, E1)])
    + '"/></svg>'
)
