"""초상화형 픽셀 캐릭터. 8배 크기로 음영까지 그린 뒤 도트로 줄이고 색 수를 제한한다."""
from functools import lru_cache
import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter

CW, CH, Q = 128, 216, 8
LOOK = {
  'lee': dict(skin='#e9bd9b', dark='#b27a5c', light='#f8dcc2', hair='#48444b', hi='#a29da5', gray=.5, suit='#1d2740', tie='#2c5fae',
              jaw=27.5, cheek=32, chin=100, glasses=1, brow=1.6, eye=6.8, droop=1.8, slim=.72, smile=1.0, age=1.0, lip='#b9736a', cut='swept'),
  'kim': dict(skin='#dfae88', dark='#a36d4e', light='#f2cfae', hair='#211e24', hi='#56505a', gray=.10, suit='#2a2d36', tie='#3568b8',
              jaw=28, cheek=33, chin=98, glasses=0, brow=2.5, eye=7.4, droop=.6, slim=.85, smile=.3, age=.8, lip='#ab665c', cut='swept'),
  'seo': dict(skin='#f0c8aa', dark='#bd8468', light='#fce4cf', hair='#2c2020', hi='#75564c', gray=.0, suit='#2c62b8', tie=None,
              jaw=22, cheek=29, chin=96, glasses=0, brow=1.5, eye=8.0, droop=.5, slim=1, smile=1.4, age=.55, lip='#c4485a', cut='bob'),
}

def curve(pts, closed=True, n=14):
    p = np.array(pts, float); m = len(p); out = []
    for i in range(m if closed else m-1):
        a, b, c, d = (p[(i+k) % m] if closed else p[min(max(i+k, 0), m-1)] for k in (-1, 0, 1, 2))
        t = np.linspace(0, 1, n, endpoint=False)[:, None]
        out.append(.5*(2*b+(c-a)*t+(2*a-5*b+4*c-d)*t**2+(3*b-a-3*c+d)*t**3))
    return [tuple(x) for x in np.vstack(out + ([] if closed else [p[-1:]]))*Q]

class Pen:
    def __init__(s): s.im = Image.new('RGB', (CW*Q, CH*Q)); s.a = Image.new('L', s.im.size)
    def mask(s, pts, blur=0, closed=True, w=0):
        m = Image.new('L', s.im.size); d = ImageDraw.Draw(m); c = curve(pts, closed)
        d.polygon(c, 255) if not w else d.line(c, 255, max(1, round(w*Q)), 'curve')
        return m.filter(ImageFilter.GaussianBlur(blur*Q)) if blur else m
    def put(s, col, m, al=1., clip=None, solid=False):
        if clip: m = ImageChops.multiply(m, clip)
        if al < 1: m = m.point(lambda v: int(v*al))
        s.im.paste(col, (0, 0), m)
        if solid: s.a = ImageChops.lighter(s.a, m)
    def fill(s, col, pts, blur=0, al=1., clip=None, solid=False): s.put(col, s.mask(pts, blur), al, clip, solid)
    def line(s, col, pts, w=1, blur=0, al=1., clip=None, solid=False): s.put(col, s.mask(pts, blur, False, w), al, clip, solid)

def oval(x, y, a, b): return [(x+a*np.cos(t), y+b*np.sin(t)) for t in np.linspace(0, 2*np.pi, 12, endpoint=False)]

def mouth(p, c, m, clip=None):
    y, D = 81, c['smile']
    if m == 0:
        p.fill(c['lip'], [(54, y-D), (60, y-1.6), (64, y-1), (68, y-1.6), (74, y-D), (69, y+2.6), (64, y+3.2), (59, y+2.6)], .3, .85)
        p.line('#6b2f2c', [(53, y-D), (59, y+.3), (64, y+.5), (69, y+.3), (75, y-D)], .9)
    else:
        h = 4.5 if m == 1 else 8.5
        p.fill(c['lip'], [(53, y-D), (60, y-2.8), (64, y-2.2), (68, y-2.8), (75, y-D), (70, y+h), (64, y+h+1.8), (58, y+h)], .2)
        hole = p.mask([(55, y-D+.4), (60, y-1), (68, y-1), (73, y-D+.4), (69, y+h-1.4), (64, y+h-.4), (59, y+h-1.4)])
        p.put('#4a1518', hole); p.fill('#f6efe6', [(55, y-2), (73, y-2), (71, y+1.7), (64, y+2.1), (57, y+1.7)], 0, 1, hole)
        if m == 2: p.fill('#c4605f', oval(64, y+h, 5.5, 3), .4, .9, hole)

def draw(who, m, blink, brow):
    c = LOOK[who]; p = Pen(); rng = np.random.default_rng(4); S, D, L = c['skin'], c['dark'], c['light']; bob = c['cut'] == 'bob'
    J, K, C = c['jaw'], c['cheek'], c['chin']
    if bob: p.fill(c['hair'], [(64, 9), (86, 13), (99, 32), (101, 62), (99, 86), (90, 95), (38, 95), (29, 86), (27, 62), (29, 32), (42, 13)], solid=True)
    # 목·상체
    p.fill(D, [(50, 82), (78, 82), (80, 112), (84, 122), (64, 136), (44, 122), (48, 112)], solid=True)
    p.fill(S, [(51, 104), (77, 104), (80, 122), (64, 132), (48, 122)], 2, .6)
    sh = [(46, 110), (28, 119), (8, 128), (1, 146), (-4, 216), (-4, 230), (132, 230), (132, 216), (127, 146), (120, 128), (100, 119), (82, 110), (64, 170)]
    suit = p.mask(sh); p.put('#eef1f6', p.mask([(46, 108), (64, 118), (82, 108), (84, 170), (64, 200), (44, 170)]), solid=True)
    p.put(c['suit'], suit, solid=True)
    p.fill('#ffffff', [(20, 122), (40, 116), (30, 150), (14, 190), (6, 150)], 7, .13, suit); p.fill('#000000', [(100, 120), (128, 130), (130, 216), (104, 216)], 8, .45, suit)
    p.fill('#eef1f6', [(45, 108), (54, 115), (64, 122), (74, 115), (83, 108), (84, 140), (67, 192), (61, 192), (44, 140)])
    if c['tie']:
        p.fill(c['tie'], [(59, 122), (69, 122), (67, 131), (73, 180), (64, 200), (55, 180), (61, 131)])
        for y in range(134, 196, 8): p.line('#ffffff', [(56, y+5), (72, y-3)], 1.3, 0, .35)
        p.fill('#000000', [(66, 122), (70, 122), (74, 190), (67, 190)], 1, .3)
        p.fill('#ffffff', [(46, 107), (62, 121), (54, 132), (44, 114)]); p.fill('#d5dbe6', [(82, 107), (66, 121), (74, 132), (84, 114)])
    for sg in (-1, 1):
        X = lambda x: 64+sg*x
        p.fill(c['suit'], [(X(19), 108), (X(24), 113), (X(33), 142), (X(24), 147), (X(27), 153), (X(2), 208), (X(9), 160)])
        p.line('#000000', [(X(24), 113), (X(33), 142), (X(24), 147), (X(27), 153), (X(4), 208)], .9, 0, .55)
        p.line('#ffffff', [(X(19), 110), (X(10), 160), (X(2), 206)], .7, 0, .22)
    p.fill(D, [(48, 92), (80, 92), (79, 106), (64, 113), (49, 106)], 2.5, .75, p.mask([(50, 90), (78, 90), (81, 118), (64, 130), (47, 118)]))
    # 귀
    if not bob:
        for sg in (-1, 1):
            X = lambda x: 64+sg*x
            p.fill(S, [(X(K-1), 53), (X(K+4), 52), (X(K+5.5), 58), (X(K+3.5), 68), (X(K-1), 72)], solid=True)
            p.line(D, [(X(K+1), 56), (X(K+3.5), 58), (X(K+1.5), 66)], 1.2, .3)
    # 얼굴형
    fp = [(64, 16), (82, 21), (64+K-1, 40), (64+K, 56), (64+K-2, 70), (64+J, 83), (64+J*.62, 93), (64, C), (64-J*.62, 93), (64-J, 83), (64-K+2, 70), (64-K, 56), (64-K+1, 40), (46, 21)]
    f = p.mask(fp); p.put(S, f, solid=True)
    p.fill(D, [(64+K+3, 36), (64+K+3, 74), (64+J+2, 90), (70, C+3), (76, 90), (64+K-7, 74), (64+K-5, 50)], 3, .75, f)   # 오른쪽 그늘
    p.fill(D, [(64-K-3, 45), (64-J-3, 88), (54, C+2), (50, 93), (64-K+4, 74), (64-K+2, 56)], 2.5, .5, f)
    p.fill(L, oval(60, 36, 15, 7), 4, .75, f); p.fill(L, oval(47, 67, 6, 5), 3, .7, f); p.fill(L, oval(80, 67, 5, 4), 3, .5, f); p.fill(L, oval(63, 92, 6, 3), 2, .55, f)
    p.fill('#d5806c', oval(45, 71, 6, 4), 3, .22, f); p.fill('#d5806c', oval(83, 71, 6, 4), 3, .22, f)
    A = c['age']
    for y in (33, 38): p.line(D, [(50, y+1), (58, y), (70, y), (79, y+1)], .8, .4, .35*A, f)
    # 눈
    for sg in (-1, 1):
        X = lambda x: 64+sg*x
        cx, w, y, dr = 14.2, c['eye'], 55, c['droop']
        p.fill(D, oval(X(cx-1), y-2, w+1, 4.4), 1.8, .55, f)
        p.line(D, [(X(cx-w+1), y+5.4), (X(cx), y+7.4), (X(cx+w), y+5.4)], 1.1, .5, .75*A, f)     # 눈밑
        p.fill(L, oval(X(cx), y+4.4, 5, 1.6), .8, .4*A, f)
        for k in (0, 1): p.line(D, [(X(cx+w+1), y+dr+k), (X(cx+w+5), y+dr-1+k*3.5)], .6, .2, .5*A, f)
        z = c['slim']; lid = [(X(cx-w), y+1.1), (X(cx-3), y-2.4*z), (X(cx+2), y-2.4*z), (X(cx+w), y+dr)]
        if blink: p.line('#3b2320', [(X(cx-w), y+1), (X(cx), y+2.4), (X(cx+w), y+dr+.6)], 1.3)
        else:
            e = p.mask(lid+[(X(cx+3), y+2.8*z), (X(cx-3), y+2.8*z)]); p.put('#f3ece6', e)
            p.fill('#2a1814', oval(X(cx-.2), y-.1, 2.9, 3), 0, 1, e); p.fill('#ffffff', oval(X(cx-.2)-1, y-1, .8, .8), 0, 1, e)
            p.line('#2e1a18', lid, 1.35 if not bob else 1.9); p.line(D, [(X(cx+w), y+dr), (X(cx), y+3), (X(cx-w), y+1.4)], .6, .1, .8)
        p.line(D, [(X(cx-w+1), y-2.2), (X(cx), y-4.6), (X(cx+w), y-1.6+dr)], .7, .2, .7)         # 쌍꺼풀 선
        b = brow; p.fill(c['hair'], [(X(6), 47-b), (X(13), 44.4-b), (X(20), 45-b), (X(24), 48-b), (X(19), 46.4-b+c['brow']*.5), (X(12), 45.6-b+c['brow']), (X(6), 47.6-b+c['brow'])], .35, .85)
    # 코·팔자주름
    p.fill(D, [(66, 50), (69, 52), (70, 66), (72, 72), (67, 73)], 1.5, .5, f); p.line(L, [(63, 50), (63, 60), (63, 69)], 2.4, .9, .85, f)
    p.fill(L, oval(63, 69.5, 2.6, 2), .8, .8, f)
    p.line(D, [(56.5, 68), (55.4, 71.5), (58.5, 73.6)], 1, .3, .9, f); p.line(D, [(71.5, 68), (72.6, 71.5), (69.5, 73.6)], 1, .3, .9, f)
    p.line('#6d3a2c', [(58.6, 73.6), (61, 73), (64, 74.6), (67, 73), (69.4, 73.6)], 1.1, .2, .8)
    for sg in (-1, 1):
        X = lambda x: 64+sg*x
        p.line(D, [(X(9), 71), (X(13.5), 76), (X(14.6), 83)], 1.2, .5, .8*A, f); p.line(D, [(X(13), 84), (X(14.5), 89)], 1, .6, .5*A, f)
    p.fill(D, oval(64, 87.5, 6, 1.4), 1, .5 if m == 0 else 0, f)
    mouth(p, c, m)
    # 머리카락
    H, G = c['hair'], c['hi']
    if bob:
        hs = [(64, 7), (84, 10), (98, 28), (102, 58), (100, 84), (92, 92), (90, 80), (93, 60), (90, 44), (80, 33), (62, 24), (52, 31), (42, 40), (36, 52), (35, 78), (37, 92), (28, 84), (26, 58), (30, 28), (44, 10)]
        flow = lambda u: [(58+u*8, 9), (64+u*30, 15+abs(u)*6), (64+u*35, 45), (64+u*36, 88)]
    else:
        hs = [(31, 58), (29, 40), (32, 23), (43, 11), (60, 6), (78, 8), (92, 18), (98, 36), (97, 58), (94, 56), (93, 43), (88, 32), (80, 26), (68, 25), (56, 27), (47, 25), (40, 31), (35, 43), (34, 56)]
        flow = lambda u: [(46+u*4, 26-u*3), (54+u*8, 15-u*5), (76+u*4, 13-u*3), (91+u*4, 29-u*3), (95+u*2, 52)]
    hm = p.mask(hs); p.fill(D, [(x, y+2.5) for x, y in hs], 1.5, .55, f); p.put(H, hm, solid=True)
    for _ in range(70):
        u = rng.uniform(-1, 1); g = rng.random() < .45
        p.line(G if g else '#0d0b10', flow(u), rng.uniform(.5, 1.2), .15, rng.uniform(.25, .6), hm)
    if not bob:
        for _ in range(22):   # 왼쪽 가르마 아래로 넘긴 옆머리
            u = rng.random(); p.line(G if rng.random() < .5 else '#0d0b10', [(46-u*3, 22-u*6), (36-u*3, 28), (32+u*2, 56)], .8, .15, .45, hm)
        p.line(D, [(46, 25), (49, 18), (54, 12)], .8, .2, .6, hm)
        for x in (32.5, 95.5): p.fill('#a5a1a8', oval(x, 49, 2.4, 9), 1, c['gray']*1.6, hm)
    p.fill(G, oval(70, 13, 16, 4), 3, .55, hm)
    # 안경 (얇은 금속테)
    if c['glasses']:
        for sg in (-1, 1):
            X = lambda x: 64+sg*x
            r = [(X(4), 50.5), (X(8), 49), (X(20), 49), (X(25), 50.8), (X(25), 57), (X(21.5), 63), (X(12), 64), (X(6), 61.5), (X(3.8), 56)]
            p.fill('#dfe9f5', r, .3, .10); p.line('#39363f', r+[r[0]], 1.15); p.line('#39363f', [(X(25), 52.5), (X(K+1), 53)], 1.3)
        p.line('#39363f', [(60, 54), (64, 52.6), (68, 54)], 1.2)
    rgb = p.im.resize((CW, CH), Image.BOX); a = p.a.resize((CW, CH), Image.BOX).point(lambda v: 255 if v > 120 else 0)
    return rgb, a

@lru_cache
def palette(who):
    s = Image.new('RGB', (CW*2, CH)); s.paste(draw(who, 0, 0, 0)[0], (0, 0)); s.paste(draw(who, 2, 0, 0)[0], (CW, 0))
    return s.quantize(72, Image.MEDIANCUT)

@lru_cache
def character(who, m, blink, brow):
    rgb, a = draw(who, m, blink, brow)
    out = rgb.quantize(palette=palette(who), dither=0).convert('RGBA'); out.putalpha(a)
    edge = Image.new('RGBA', out.size, '#0c0a12'); edge.putalpha(a.filter(ImageFilter.MaxFilter(3))); edge.alpha_composite(out)
    return edge
