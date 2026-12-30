"""픽셀 정치 숏츠 생성기.  python3 shorts/make.py shorts/episodes/XXX.json"""
import json, sys, wave, subprocess, tempfile
from pathlib import Path
import numpy as np
from functools import lru_cache
import portrait
from PIL import Image, ImageChops, ImageDraw, ImageFont

ROOT = Path(__file__).parent
W, H, S, FPS, SR = 270, 480, 4, 30, 44100   # 저해상도 캔버스를 4배 확대 = 1080x1920
RED, YEL, WHT, INK, GRY = '#e61e2b', '#ffd83d', '#ffffff', '#12121c', '#a9adc4'
FONT = ImageFont.truetype(str(ROOT/'fonts'/'Galmuri11.ttf'), 12)  # Bold는 '통'이 '동'처럼 뭉개져 쓰지 않음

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

@lru_cache
def character(who, m, blink, brow):
    p = ROOT/'sprites'/f'{who}_{m}{int(blink)}.png'   # photo.py로 만든 픽셀 그림. 없으면 그린 캐릭터
    return Image.open(p).convert('RGBA') if p.exists() else portrait.character(who, m, blink, brow)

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
    y0 = {'quote': 54, 'calc': 172}.get(ty, 128)            # 발언 장면은 얼굴을 위로 올려 입이 보이게
    k = W//ch.width; ch = ch.resize((ch.width*k, ch.height*k), 0); im.paste(ch, ((W-ch.width)//2, y0 + bob*2), ch)
    b = y0 + ch.height - 4                 # 사진이 끝나는 곳부터 뉴스 데스크
    if b < H:
        d = ImageDraw.Draw(im); d.rectangle((0, b, W, H), '#141a30'); d.rectangle((0, b, W, b+5), '#2c3a66'); d.rectangle((0, b+6, W, b+8), RED)
        for x in range(0, W, 30): d.line((x, b+9, x, H), '#1d2542')
    if ty == 'quote':          # 오른쪽 하단 발언 자막 (쇼츠 버튼 영역은 피함)
        panel(im, (24, 288, 238, 354))
        ImageDraw.Draw(im).rectangle((24, 270, 34+int(FONT.getlength(ep['name'])), 287), RED); text(im, (29, 271), ep['name'], WHT, edge=None)
        for j, l in enumerate(reveal(sc['lines'], t)): text(im, (230, 292+j*29), l, WHT if j == 0 else YEL, 2, anchor='r')
    elif ty == 'calc':
        panel(im, (22, 32, 248, 170)); text(im, (W//2, 37), sc['title'], WHT, anchor='c')
        for j, (a, b) in enumerate(sc['rows']):
            if t > .5 + j*1.3:
                y = 53 + j*32; last = j == len(sc['rows'])-1
                text(im, (32, y+8), a, GRY); text(im, (238, y), b, YEL if last else WHT, 2, anchor='r')
        text(im, (W//2, 151), sc['note'], GRY, bold=0, anchor='c', edge=None)
    else:
        dy = max(0, int((.2-t)*80)); y = 44 - dy
        for l in sc['lines']: text(im, (W//2, y), l, WHT, 3, anchor='c'); y += 40
        if t > .8: text(im, (W//2 + (int(t*30) % 2 if t < 1.1 else 0)*3, y if len(sc['lines']) == 1 else 330), sc['accent'], YEL, 3 if ty == 'punch' else 2, anchor='c')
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
