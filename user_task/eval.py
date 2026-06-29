# -*- coding: utf-8 -*-
import cv2
import numpy as np
import heapq

"""
Решение квалификационной задачи «Поиск кратчайшего маршрута».

Схема дорог фиксированная (меняются только синяя/красная точки), поэтому
дорожная сеть зашита как ориентированный граф полос движения, а сам поиск —
Дейкстра с учётом стоимости манёвров на перекрёстках.

Геометрия (изображение 611x571):
  Вертикальные дороги (рельсы по x): 31/57 — левое кольцо, 294/320 — центр,
                                     557/583 — правое кольцо.
  Горизонтальные дороги (рельсы по y): 26/52 — верх, 270/296 — центр,
                                       513/539 — низ.
  Перекрёстки: 1(307,39) 2(44,283) 3(307,283) 4(570,283) 5(307,526);
  углы кольца: TL TR BL BR (проходные, не перекрёстки).

Движение правостороннее, прерывистую пересекать нельзя => каждая полоса
односторонняя, и сторона полосы однозначно задаёт направление движения.
"""

# --- рельсы полос: координата -> направление движения ---------------------
V_RAILS = {31: 'S', 57: 'N', 294: 'S', 320: 'N', 557: 'S', 583: 'N'}  # верт. дороги
H_RAILS = {26: 'W', 52: 'E', 270: 'W', 296: 'E', 513: 'W', 539: 'E'}  # гор. дороги

VROAD = {31: 'L', 57: 'L', 294: 'C', 320: 'C', 557: 'R', 583: 'R'}
HROAD = {26: 'T', 52: 'T', 270: 'C', 296: 'C', 513: 'B', 539: 'B'}
# узлы вдоль дороги: для верт. дорог по y, для гор. — по x
VNODE = {'L': {39: 'TL', 283: 2, 526: 'BL'},
         'C': {39: 1, 283: 3, 526: 5},
         'R': {39: 'TR', 283: 4, 526: 'BR'}}
HNODE = {'T': {44: 'TL', 307: 1, 570: 'TR'},
         'C': {44: 2, 307: 3, 570: 4},
         'B': {44: 'BL', 307: 5, 570: 'BR'}}
VY = [39, 283, 526]
HX = [44, 307, 570]
INT = {1, 2, 3, 4, 5}

# --- ориентированный граф полос: узел -> [(сосед, направление, длина)] -----
ADJ = {}
def _add(a, b, h, c):
    ADJ.setdefault(a, []).append((b, h, c))

# внутренний «крест» (вертикали = 10, горизонтали = 12)
_add(1, 3, 'S', 10); _add(3, 1, 'N', 10); _add(3, 5, 'S', 10); _add(5, 3, 'N', 10)
_add(2, 3, 'E', 12); _add(3, 2, 'W', 12); _add(3, 4, 'E', 12); _add(4, 3, 'W', 12)
# кольцо (прямые участки до углов)
_add('TL', 1, 'E', 12); _add(1, 'TL', 'W', 12); _add(1, 'TR', 'E', 12); _add('TR', 1, 'W', 12)
_add('TR', 4, 'S', 10); _add(4, 'TR', 'N', 10); _add(4, 'BR', 'S', 10); _add('BR', 4, 'N', 10)
_add('BR', 5, 'W', 12); _add(5, 'BR', 'E', 12); _add(5, 'BL', 'W', 12); _add('BL', 5, 'E', 12)
_add('BL', 2, 'N', 10); _add(2, 'BL', 'S', 10); _add(2, 'TL', 'N', 10); _add('TL', 2, 'S', 10)

RIGHT = {'N': 'E', 'E': 'S', 'S': 'W', 'W': 'N'}
LEFT = {'N': 'W', 'W': 'S', 'S': 'E', 'E': 'N'}


def _turn_cost(node, hin, hout):
    """Стоимость манёвра в узле: перекрёсток (прямо 13/направо 9/налево 14)
       или угол кольца (поворот по внутренней 28 / внешней полосе 33)."""
    if hin == hout:
        return 13 if node in INT else None          # прямо через угол невозможно
    if hout == RIGHT[hin]:
        return 9 if node in INT else 28
    if hout == LEFT[hin]:
        return 14 if node in INT else 33
    return None                                       # разворот запрещён


def _snap(x, y):
    """Привязать точку к полосе: (тип, дорога, направление, координата вдоль)."""
    dv = min(abs(x - r) for r in V_RAILS)
    dh = min(abs(y - r) for r in H_RAILS)
    if dv <= dh:
        rail = min(V_RAILS, key=lambda r: abs(x - r))
        return 'V', VROAD[rail], V_RAILS[rail], y
    rail = min(H_RAILS, key=lambda r: abs(y - r))
    return 'H', HROAD[rail], H_RAILS[rail], x


def _node_along(kind, road, head, pos, ahead):
    """Ближайший узел по ходу (ahead=True) или против хода движения."""
    seq = VY if kind == 'V' else HX
    table = (VNODE if kind == 'V' else HNODE)[road]
    forward_inc = head in ('S', 'E')                  # ход = рост координаты
    inc = forward_inc if ahead else (not forward_inc)
    if inc:
        cands = [v for v in seq if v > pos + 1e-6]
        v = min(cands) if cands else None
    else:
        cands = [v for v in seq if v < pos - 1e-6]
        v = max(cands) if cands else None
    return table[v] if v is not None else None


def _between(kind, road, head, p0, p1):
    """Перекрёстки строго между p0 и p1 на одной полосе, по ходу p0->p1."""
    seq = VY if kind == 'V' else HX
    table = (VNODE if kind == 'V' else HNODE)[road]
    lo, hi = min(p0, p1), max(p0, p1)
    nodes = [table[v] for v in seq if lo + 1e-6 < v < hi - 1e-6]
    if p0 > p1:
        nodes = nodes[::-1]
    return [n for n in nodes if n in INT]


def _dijkstra(s_next, start_head, e_prev, end_head):
    start = (s_next, start_head)
    dist = {start: 0}
    prev = {}
    cnt = 0
    pq = [(0, 0, start)]
    END = ('END', '*')
    while pq:
        d, _, st = heapq.heappop(pq)
        if d > dist.get(st, 1e9):
            continue
        node, hin = st
        if node == e_prev:                            # выход на полосу финиша
            c = _turn_cost(e_prev, hin, end_head)
            if c is not None:
                nd = d + c
                if nd < dist.get(END, 1e9):
                    dist[END] = nd; prev[END] = st; cnt += 1
                    heapq.heappush(pq, (nd, cnt, END))
        if node == 'END':
            continue
        for nbr, hout, base in ADJ.get(node, []):
            tc = _turn_cost(node, hin, hout)
            if tc is None:
                continue
            nd = d + tc + base
            nst = (nbr, hout)
            if nd < dist.get(nst, 1e9):
                dist[nst] = nd; prev[nst] = st; cnt += 1
                heapq.heappush(pq, (nd, cnt, nst))
    if END not in dist:
        return []
    seq = []
    cur = prev[END]
    while cur in prev:
        seq.append(cur[0]); cur = prev[cur]
    seq.append(cur[0])
    seq.reverse()
    return [n for n in seq if n in INT]


def _find_dot(image, which):
    """Центроид синей/красной точки. image — BGR (cv2)."""
    b = image[:, :, 0].astype(np.int32)
    g = image[:, :, 1].astype(np.int32)
    r = image[:, :, 2].astype(np.int32)
    if which == 'blue':
        mask = (b > 110) & (r < 100) & (g < 100)
    else:
        mask = (r > 110) & (b < 100) & (g < 100)
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    return float(xs.mean()), float(ys.mean())


def find_the_shortest_way(image) -> list:
    """
        Функция для нахождения кратчайшего маршрута из точки A (синяя точка)
        в точку B (красная точка).

        Входные данные: изображение (bgr), прочитано cv2.imread
        Выходные данные: список из пройденных перекрестков, напр. [4, 5, 3] или [].
    """
    blue = _find_dot(image, 'blue')
    red = _find_dot(image, 'red')
    if blue is None or red is None:
        return []

    bx, by = blue
    rx, ry = red
    sk, sroad, shead, spos = _snap(bx, by)
    ek, eroad, ehead, epos = _snap(rx, ry)

    # старт и финиш на одной полосе, финиш по ходу движения впереди:
    # путь — это только перекрёстки между ними (часто пусто)
    if sk == ek and sroad == eroad and shead == ehead:
        ahead = (shead in ('S', 'E') and epos > spos) or \
                (shead in ('N', 'W') and epos < spos)
        if ahead:
            return _between(sk, sroad, shead, spos, epos)

    s_next = _node_along(sk, sroad, shead, spos, ahead=True)
    e_prev = _node_along(ek, eroad, ehead, epos, ahead=False)
    if s_next is None or e_prev is None:
        return []
    return _dijkstra(s_next, shead, e_prev, ehead)
