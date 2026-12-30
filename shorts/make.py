"""픽셀 정치 숏츠 생성기.  python3 shorts/make.py shorts/episodes/XXX.json"""
import json, sys, wave, subprocess, tempfile
from pathlib import Path
import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFont

ROOT = Path(__file__).parent
W, H, S, FPS, SR = 270, 480, 4, 30, 44100   # 저해상도 캔버스를 4배 확대 = 1080x1920
RED, YEL, WHT, INK, GRY = '#e61e2b', '#ffd83d', '#ffffff', '#12121c', '#a9adc4'
FONT = ImageFont.truetype(str(ROOT/'fonts'/'Galmuri11.ttf'), 12)  # Bold는 '통'이 '동'처럼 뭉개져 쓰지 않음

LOOK = {  # 사진을 쓰지 않고 새로 그리는 캐리커처
  'lee': dict(skin='#f0c39c', shade='#d59d78', hair='#4a4a55', hi='#777785', suit='#1f2c4d', tie='#2f6fd6', glasses=1, style='part'),
  'kim': dict(skin='#e9b98f', shade='#c99470', hair='#20202a', hi='#41414f', suit='#30323c', tie='#2f6fd6', glasses=0, style='part'),
  'seo': dict(skin='#f5cdab', shade='#dca585', hair='#2b1d1c', hi='#553b36', suit='#2f6fd6', tie=None, glasses=0, style='bob'),
}

def text(im, xy, s, fill, k=1, bold=1, anchor='l', edge=INK):
    """k배 도트 확대 글자. 외곽선 포함. anchor: l/c/r"""
    f = FONT; w = int(f.getlength(s)) + 2
    m = Image.new('L', (w, 16), 0); d = ImageDraw.Draw(m); d.fontmode = '1'
    d.text((1, 1), s, 255, font=f)
    m = m.resize((w*k, 16*k), 0)
    if bold and k > 1:                 # 획만 살짝 두껍게 (글자 속 공간은 유지)
        m = ImageChops.lighter(m, ImageChops.offset(m, 1, 0))
        if k > 2: m = ImageChops.lighter(m, ImageChops.offset(m, 0, 1))
    x = xy[0] - {'l': 0, 'c': w*k//2, 'r': w*k}[anchor]; y = xy[1]
    if edge:
        for dx in (-k, 0, k):
            for dy in (-k, 0, k): im.paste(edge, (x+dx, y+dy), m)
    im.paste(fill, (x, y), m)

def character(who, mouth, blink, brow):
    c = LOOK[who]; im = Image.new('RGBA', (84, 96)); d = ImageDraw.Draw(im); R = d.rectangle; P = d.polygon
    if c['style'] == 'bob':
        d.rounded_rectangle((16, 6, 67, 62), 15, c['hair'], INK)
    # 몸
    P([(4, 95), (8, 78), (28, 70), (55, 70), (75, 78), (79, 95)], c['suit'], INK)
    R((35, 60, 48, 73), c['shade'])
    P([(31, 70), (52, 70), (42, 92)], WHT)
    if c['tie']:
        P([(39, 73), (44, 73), (46, 95), (37, 95)], c['tie'])
    P([(28, 70), (32, 69), (40, 95), (30, 95)], c['suit'], INK)
    P([(55, 70), (51, 69), (43, 95), (53, 95)], c['suit'], INK)
    # 머리
    if c['style'] != 'bob':
        R((17, 34, 21, 45), c['skin'], INK); R((62, 34, 66, 45), c['skin'], INK)
    d.rounded_rectangle((20, 12, 63, 66), 16, c['skin'], INK)
    d.line((26, 60, 32, 64), c['shade']); d.line((57, 60, 51, 64), c['shade'])
    if c['style'] == 'bob':
        P([(20, 34), (20, 14), (32, 6), (52, 6), (63, 14), (63, 34), (56, 22), (38, 18), (27, 26)], c['hair'])
        R((17, 28, 21, 58), c['hair']); R((62, 28, 66, 58), c['hair'])
    else:
        P([(18, 35), (18, 15), (28, 6), (52, 5), (63, 12), (65, 35), (61, 25), (54, 19), (32, 20), (23, 26)], c['hair'], INK)
        R((19, 25, 21, 36), c['hair']); R((62, 25, 64, 36), c['hair'])
    d.line((33, 10, 50, 9), c['hi']); d.line((30, 13, 41, 12), c['hi'])
    # 눈썹·눈
    for x0 in (27, 46):
        R((x0, 30-brow, x0+9, 31-brow), c['hair'])
        if blink: R((x0+1, 38, x0+8, 38), INK)
        else:
            R((x0+1, 36, x0+8, 39), WHT); R((x0+4, 36, x0+6, 39), INK); R((x0+1, 35, x0+8, 35), INK)
    if c['glasses']:
        for x0 in (25, 44): R((x0, 33, x0+13, 42), None, '#2b2b36')
        R((39, 36, 43, 36), '#2b2b36'); R((21, 36, 24, 36), '#2b2b36'); R((58, 36, 62, 36), '#2b2b36')
    R((40, 41, 42, 48), c['shade']); R((38, 48, 44, 49), c['shade'])
    d.line((31, 49, 28, 54), c['shade']); d.line((52, 49, 55, 54), c['shade'])
    # 입: 0 다묾 / 1 반쯤 / 2 크게
    if mouth == 0: R((35, 56, 48, 57), '#8e3f3a')
    else:
        h = 3 if mouth == 1 else 6
        R((35, 55, 48, 55+h), '#5a1518'); R((36, 55, 47, 56), WHT)
        if mouth == 2: R((38, 60, 45, 61), '#d9646a')
    return im

def background(t, hot):
    im = Image.new('RGB', (W, H), '#1b1b3a' if not hot else '#4a0d1c'); d = ImageDraw.Draw(im)
    a = '#232350' if not hot else '#651226'; o = int(t*12) % 24
    for y in range(-24, H+24, 24):
        for x in range(-24, W+24, 24):
            if (x//24 + y//24) % 2: d.rectangle((x+o, y+o, x+o+23, y+o+23), a)
    return im

def panel(im, box, fill=INK, edge=WHT):
    d = ImageDraw.Draw(im); x0, y0, x1, y1 = box
    d.rectangle((x0+3, y0+3, x1+3, y1+3), '#000000'); d.rectangle(box, fill, edge, 2)

def reveal(lines, t, cps=9):
    n = int(t*cps); out = []
    for l in lines: out.append(l[:max(0, n)]); n -= len(l)
    return out

def typing(sc, t, cps=9): return t*cps < sum(map(len, sc['lines']))

def frame(ep, i, sc, t, T):
    ty = sc['type']; im = background(T, ty == 'punch')
    talk = ty == 'quote' and typing(sc, t)
    m = [2, 1, 2, 0, 1][int(t*10) % 5] if talk else 0
    bob = int(t*5) % 2 if talk else 0
    ch = character(ep['character'], m, (T % 2.7) < .12, 2 if ty == 'punch' or bob else 0)
    # 뉴스 화면 상단
    d = ImageDraw.Draw(im); d.rectangle((0, 40, W, 62), RED)
    text(im, (12, 43), '오늘의 발언', WHT, edge=None); text(im, (W-12, 43), ep['tag'], WHT, bold=0, anchor='r', edge=None)
    k, x, y = {'quote': (3, 0, 62), 'calc': (2, 51, 176)}.get(ty, (2, 51, 150))   # 발언 장면은 클로즈업
    ch = ch.resize((84*k, 96*k), 0); im.paste(ch, (x, y + bob*2), ch)
    d = ImageDraw.Draw(im); d.rectangle((0, 342, W, H), INK); d.rectangle((0, 342, W, 344), RED)
    text(im, (12, 350), ep['name'], YEL)
    
    for j, l in enumerate(ep['source']): text(im, (12, 366+j*14), l, GRY, bold=0, edge=None)
    if ty == 'quote':          # 오른쪽 하단 발언 자막 (쇼츠 버튼 영역은 피함)
        panel(im, (24, 270, 238, 336))
        for j, l in enumerate(reveal(sc['lines'], t)): text(im, (230, 274+j*29), l, WHT if j == 0 else YEL, 2, anchor='r')
    elif ty == 'calc':
        panel(im, (22, 68, 248, 206)); text(im, (W//2, 73), sc['title'], WHT, anchor='c')
        for j, (a, b) in enumerate(sc['rows']):
            if t > .5 + j*1.3:
                y = 89 + j*32; last = j == len(sc['rows'])-1
                text(im, (32, y+8), a, GRY); text(im, (238, y), b, YEL if last else WHT, 2, anchor='r')
        text(im, (W//2, 187), sc['note'], GRY, bold=0, anchor='c', edge=None)
    else:
        dy = max(0, int((.2-t)*80)); y = 74 - dy
        for l in sc['lines']: text(im, (W//2, y), l, WHT, 3, anchor='c'); y += 40
        if t > .8: text(im, (W//2 + (int(t*30) % 2 if t < 1.1 else 0)*3, y if len(sc['lines']) == 1 else 290), sc['accent'], YEL, 3 if ty == 'punch' else 2, anchor='c')
    return im.resize((W*S, H*S), 0)

def audio(ep, path):
    total = sum(s['sec'] for s in ep['scenes']); a = np.zeros(int(total*SR)+SR); rng = np.random.default_rng(7)
    def note(at, f, dur, v, duty=.5):
        n = int(dur*SR); x = np.arange(n)/SR; k = int(at*SR)
        if k+n <= len(a): a[k:k+n] += np.where((x*f) % 1 < duty, v, -v)*np.exp(-x*3/dur)
    for j in range(int(total/.25)):      # 직접 합성한 칩튠 배경음
        note(j*.25, [110, 110, 131, 98][j//8 % 4]*(1+(j % 2)), .2, .05)
        if j % 4 == 2: k = int(j*.25*SR); a[k:k+2500] += rng.uniform(-.05, .05, 2500)*np.linspace(1, 0, 2500)
    at = 0
    for sc in ep['scenes']:
        note(at, 660, .12, .12); note(at+.08, 990, .15, .1)
        if sc['type'] == 'quote':        # 실제 목소리가 아닌 게임식 대사음
            for n, c in enumerate(''.join(sc['lines'])):
                if c != ' ': note(at+n/9, 190+rng.integers(0, 5)*18, .07, .16, .25)
        if sc['type'] == 'calc':
            for j in range(len(sc['rows'])): note(at+.5+j*1.3, 880-j*220, .3, .16)
        if sc['type'] == 'punch':
            for j, f in enumerate((392, 370, 349, 330)): note(at+.8+j*.18, f, .3, .15)
        at += sc['sec']
    with wave.open(path, 'wb') as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((np.clip(a[:int(total*SR)]*1.6, -1, 1)*32000).astype('<i2').tobytes())

def main(p):
    ep = json.loads(Path(p).read_text()); out = ROOT/'out'/(Path(p).stem+'.mp4'); out.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        audio(ep, tmp+'/a.wav')
        ff = subprocess.Popen(['ffmpeg', '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W*S}x{H*S}', '-r', str(FPS), '-i', '-',
            '-i', tmp+'/a.wav', '-c:v', 'libx264', '-crf', '16', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-shortest', '-movflags', '+faststart', str(out)], stdin=subprocess.PIPE)
        T = 0
        for i, sc in enumerate(ep['scenes']):
            for n in range(round(sc['sec']*FPS)):
                ff.stdin.write(frame(ep, i, sc, n/FPS, T).tobytes()); T += 1/FPS
        ff.stdin.close()
        if ff.wait(): sys.exit('ffmpeg 실패')
    print(out)

if __name__ == '__main__': main(sys.argv[1])
