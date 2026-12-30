"""실제 사진 -> 픽셀 캐릭터. 입 벌림과 눈 깜빡임을 도트 단위로 만들어 sprites/ 에 저장한다.
사용: photos/<인물>.jpg 를 넣고  python photo.py <인물>   (원본 사진은 git에 올리지 않음)
필요: pip install "mediapipe<0.10.22" """
from functools import lru_cache
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

DIR = Path(__file__).parent/'photos'
CW, CH = 90, 160
HEAD = 60            # 캔버스에서 이마 위~턱 높이(도트). 줄이면 더 거친 픽셀이 된다
COLORS = 26
GLASSES = {'lee'}

def find(who):
    return next((p for e in ('jpg', 'jpeg', 'png', 'webp') if (p := DIR/f'{who}.{e}').exists()), None)

@lru_cache
def base(path):
    import mediapipe as mp
    im = Image.open(path).convert('RGB'); a = np.array(im); h, w = a.shape[:2]
    with mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=5, refine_landmarks=True, min_detection_confidence=.3) as fm:
        r = fm.process(a)
    if not r.multi_face_landmarks: raise SystemExit(f'{path}: 얼굴을 찾지 못했습니다. 얼굴이 크게 나온 사진을 쓰세요.')
    L = max((np.array([(p.x*w, p.y*h) for p in f.landmark]) for f in r.multi_face_landmarks), key=lambda q: np.ptp(q[:, 1]))
    top, chin = L[10], L[152]; fh = np.hypot(*(chin-top)); k = HEAD/(fh*1.28)      # 머리카락 높이 포함
    x0 = (L[234][0]+L[454][0])/2 - CW/2/k; y0 = top[1]-fh*.34 - 7/k
    box = tuple(int(round(v)) for v in (x0, y0, x0+CW/k, y0+CH/k))
    with mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=0) as s:
        cut = im.crop(box); seg = s.process(np.array(cut)).segmentation_mask
    inside = Image.new('L', im.size, 255).crop(box)      # 사진 밖으로 나간 영역은 투명
    mask = np.minimum(seg, np.array(inside)/255.)
    f = max(3, int(fh/70)) | 1                           # 사진 질감을 뭉개 붓으로 칠한 듯한 면으로
    cut = cut.filter(ImageFilter.MedianFilter(min(f, 7)))
    small = cut.resize((CW, CH), Image.BOX).filter(ImageFilter.UnsharpMask(1.2, 90, 2))
    small = ImageEnhance.Color(ImageEnhance.Contrast(small).enhance(1.15)).enhance(1.3)
    alpha = np.array(Image.fromarray((mask*255).astype('uint8')).resize((CW, CH), Image.BOX)) > 128
    P = (L-[x0, y0])*k
    rgb = np.array(small)
    # 배경색이 묻은 가장자리 도트는 안쪽 색으로 덮는다
    pad = np.pad(alpha, 1, mode='edge'); core = alpha.copy()
    for dy, dx in ((0, 1), (2, 1), (1, 0), (1, 2)): core &= pad[dy:dy+CH, dx:dx+CW]
    bg = rgb[~alpha].mean(0) if (~alpha).any() else None
    if bg is not None:
        near = np.abs(rgb.astype(float)-bg).sum(2) < 210
        near[int(P[152][1])+3:] = False                   # 옷 색은 건드리지 않음
        alpha &= ~(near & ~core)
        for y, x in zip(*np.where(alpha & ~core)):
            ys, xs = np.where(core[max(0, y-2):y+3, max(0, x-2):x+3])
            if len(ys): rgb[y, x] = np.median(rgb[max(0, y-2):y+3, max(0, x-2):x+3][ys, xs], axis=0)
    v = rgb.astype(float); blue = v[..., 2]-v[..., 0] > 95    # 배경에서 번진 파란 점은 회색조로
    v[blue] = v[blue].mean(1, keepdims=True)*[.55, .58, .7]; rgb = v.astype('uint8')
    last = min(CH, int((h-y0)*k)-1); rgb, alpha = rgb[:last], alpha[:last]   # 아래는 make.py가 데스크로 가린다
    return rgb, alpha, P

def draw(path, m, blink):
    src, al, P = base(path); CH = len(src); a = src.astype(float).copy(); alpha = al.copy()
    if blink:
        tone = np.median(np.array([src[int(P[i][1]), int(P[i][0])] for i in (50, 280, 101, 330, 151)], float), axis=0)
        for up, lo, l, r in ((159, 145, 33, 133), (386, 374, 362, 263)):
            x0, x1 = sorted((P[l][0], P[r][0])); yt, yb = P[up][1], P[lo][1]
            for x in range(int(x0), int(np.ceil(x1))+1):
                y1 = int(round(yt))-1; low = int(round(yb))
                a[y1:low+1, x] = tone*.86; a[low, x] = tone*.35
    if m:
        s0 = 2 if m == 1 else 4; teeth = P[14][1]-P[13][1] < 1.5; b = a.copy(); ab = alpha.copy()
        cl, cr = sorted((P[78], P[308]), key=lambda q: q[0]); cx = (cl[0]+cr[0])/2; half = (cr[0]-cl[0])/2
        fw = (P[454][0]-P[234][0])/2; chin = P[152][1]; mid = (P[13][1]+P[14][1])/2
        for x in range(max(0, int(cx-fw)), min(CW, int(cx+fw)+1)):
            u = (x-cx)/fw; s = s0*max(0, 1-u*u); v = min(1, abs(x-cx)/half)
            lip = mid+(np.interp(x, [cl[0], cx, cr[0]], [cl[1], mid, cr[1]])-mid)
            for y in range(int(lip), min(CH, int(chin+16))):
                d = s*min(1, max(0, (chin+16-y)/16)) if y > chin else s
                q = min(CH-1, max(lip, y-d)); a[y, x] = b[int(round(q)), x]; alpha[y, x] = ab[int(round(q)), x]
            if v < 1:
                g = s0*np.sqrt(1-v*v); t = int(round(lip))
                for y in range(t, t+int(round(g))): a[y, x] = (238, 230, 222) if teeth and y == t and v < .8 else (70, 22, 24)
    if Path(path).stem in GLASSES:       # 가는 테는 축소하면 사라지므로 도트로 다시 그린다
        im = Image.fromarray(a.clip(0, 255).astype('uint8')); d = ImageDraw.Draw(im); boxes = []
        for i, j in ((33, 133), (362, 263)):
            c = (P[i]+P[j])/2; w = abs(P[j][0]-P[i][0])*.88
            boxes.append((round(c[0]-w), round(c[1]-w*.55), round(c[0]+w), round(c[1]+w*.85)))
        for q in boxes: d.rounded_rectangle(q, 3, None, '#6b4a42')
        l, rr = sorted(boxes); y = l[1]+3
        d.line((l[2], y, rr[0], y), '#6b4a42'); d.line((round(P[234][0]), y, l[0], y), '#6b4a42'); d.line((rr[2], y, round(P[454][0]), y), '#6b4a42')
        a = np.array(im)
    return Image.fromarray(a.clip(0, 255).astype('uint8')), Image.fromarray((alpha*255).astype('uint8'))

@lru_cache
def palette(path):
    n = draw(path, 0, 0)[0]; s = Image.new('RGB', (CW*2, n.height)); s.paste(n, (0, 0)); s.paste(draw(path, 2, 0)[0], (CW, 0))
    return s.quantize(COLORS, Image.MEDIANCUT)

@lru_cache
def character(path, m, blink):
    rgb, a = draw(path, m, blink); a = a.filter(ImageFilter.MedianFilter(3))
    out = rgb.quantize(palette=palette(path), dither=0).convert('RGBA'); out.putalpha(a)
    edge = Image.new('RGBA', out.size, '#0c0a12'); edge.putalpha(a.filter(ImageFilter.MaxFilter(3))); edge.alpha_composite(out)
    return edge

if __name__ == '__main__':
    import sys
    for who in sys.argv[1:]:
        out = DIR.parent/'sprites'; out.mkdir(exist_ok=True)
        for m in (0, 1, 2):
            for b in (0, 1): character(str(find(who)), m, b).save(out/f'{who}_{m}{b}.png')
        print(who, '완료')
