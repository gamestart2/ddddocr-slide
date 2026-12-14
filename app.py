from flask import Flask, request, jsonify
import base64, io, statistics, re, ast, operator
from PIL import Image
import numpy as np
import cv2
import urllib.request

app = Flask(__name__)

# 缺口不可能贴在最左侧，候选值小于该阈值视为模板匹配失误
MIN_X = 30

# ddddocr OCR/滑块识别器（容器启动时已安装；加载失败不影响 OpenCV 策略）
try:
    import ddddocr
    _ocr = ddddocr.DdddOcr(show_ad=False)
except Exception as e:
    print('[init] ddddocr 不可用，仅用 OpenCV 策略:', e, flush=True)
    _ocr = None

# ddddocr 目标检测器（det=True，用于 detection/select）
try:
    import ddddocr
    _det = ddddocr.DdddOcr(det=True, show_ad=False)
except Exception as e:
    print('[init] ddddocr det 不可用:', e, flush=True)
    _det = None

# 版本自检：识别行为与内置 ONNX 模型强相关，版本漂移会让脚本突然失效。
# 容器 CMD 是 `pip install flask ddddocr`（无版本锁），这里至少把漂移显式告警出来。
try:
    import importlib.metadata as _meta
    _DDDDOCR_VERSION = _meta.version('ddddocr')
    print('[init] ddddocr version=%s (期望 1.6.1)' % _DDDDOCR_VERSION, flush=True)
    if _DDDDOCR_VERSION != '1.6.1':
        print('[WARN] ddddocr 版本与预期不符, 识别行为可能变化', flush=True)
except Exception as _ve:
    _DDDDOCR_VERSION = 'unknown'
    print('[init] 无法读取 ddddocr 版本:', _ve, flush=True)

# 限定字符集模型：/classification 传 ranges=1 时启用，消除"幽照/记/六"这类汉字噪声。
try:
    _ocr_ranged = ddddocr.DdddOcr(show_ad=False)
    _ocr_ranged.set_ranges('0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ')
except Exception as e:
    print('[init] ddddocr ranged 不可用:', e, flush=True)
    _ocr_ranged = None


def get_image_bytes(image_data):
    """统一获取图片字节：支持 http(s) URL / base64 字符串 / bytes"""
    if isinstance(image_data, bytes):
        return image_data
    if isinstance(image_data, str):
        s = image_data.strip()
        if s.startswith('http://') or s.startswith('https://'):
            with urllib.request.urlopen(s, timeout=15) as resp:
                return resp.read()
        return base64.b64decode(s)
    raise ValueError("Unsupported image data type")


def image_to_base64(image, format='PNG'):
    buffered = io.BytesIO()
    image.save(buffered, format=format)
    return base64.b64encode(buffered.getvalue()).decode('utf-8')


def _crop_block_to_content(blk_pil):
    """裁剪滑块图的有效内容，返回 (rgb模板, alpha掩码)"""
    arr = np.array(blk_pil.convert('RGBA'))
    a = arr[:, :, 3]
    rgb = arr[:, :, :3]
    if a.min() < 10:
        nw = a >= 10
    else:
        nw = ~((rgb[:, :, 0] > 235) & (rgb[:, :, 1] > 235) & (rgb[:, :, 2] > 235))
        ratio = nw.sum() / float(arr.shape[0] * arr.shape[1])
        if ratio < 0.02 or ratio > 0.95:
            nw = np.ones(arr.shape[:2], dtype=bool)
    ys, xs = np.where(nw)
    if len(xs) == 0:
        ys, xs = np.where(a >= 10)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    x0 = max(0, x0 - 1); y0 = max(0, y0 - 1)
    x1 = min(arr.shape[1] - 1, x1 + 1); y1 = min(arr.shape[0] - 1, y1 + 1)
    tpl = rgb[y0:y1 + 1, x0:x1 + 1].copy()
    mask = (a[y0:y1 + 1, x0:x1 + 1] >= 10).astype(np.uint8) * 255
    return tpl, mask


def _match_masked(bg_gray, tpl_gray, mask, method):
    try:
        res = cv2.matchTemplate(bg_gray, tpl_gray, method, mask=mask.astype(np.float32))
        _, _, _, maxloc = cv2.minMaxLoc(res)
        return int(maxloc[0])
    except Exception:
        return None


def _match_canny(bg_rgb, tpl_rgb):
    """边缘匹配：对噪声/纹理背景更稳"""
    try:
        bg_e = cv2.Canny(cv2.cvtColor(bg_rgb, cv2.COLOR_RGB2GRAY), 100, 200)
        tp_e = cv2.Canny(cv2.cvtColor(tpl_rgb, cv2.COLOR_RGB2GRAY), 100, 200)
        if tp_e.shape[0] >= bg_e.shape[0] or tp_e.shape[1] >= bg_e.shape[1]:
            return None
        res = cv2.matchTemplate(bg_e, tp_e, cv2.TM_CCOEFF_NORMED)
        _, _, _, maxloc = cv2.minMaxLoc(res)
        return int(maxloc[0])
    except Exception:
        return None


def _match_ddddocr(bg_bytes, blk_bytes):
    """ddddocr slide_match 兜底（注意参数顺序：target=滑块, background=背景）"""
    if _ocr is None:
        return None
    for simple in (True, False):
        try:
            r = _ocr.slide_match(blk_bytes, bg_bytes, simple_target=simple)
            t = r.get('target') if isinstance(r, dict) else None
            if isinstance(t, (list, tuple)) and t:
                return int(t[0])
        except Exception:
            continue
    return None


def _match_x(bg_b64, blk_b64):
    bg_bytes = base64.b64decode(bg_b64)
    blk_bytes = base64.b64decode(blk_b64)
    bg = np.array(Image.open(io.BytesIO(bg_bytes)).convert('RGB'))
    blk = Image.open(io.BytesIO(blk_bytes))
    tpl, mask = _crop_block_to_content(blk)

    bg_w = bg.shape[1]
    tw = tpl.shape[1]
    if tw >= bg_w:
        return -1

    bg_gray = cv2.cvtColor(bg, cv2.COLOR_RGB2GRAY).astype(np.float32)
    tpl_gray = cv2.cvtColor(tpl, cv2.COLOR_RGB2GRAY).astype(np.float32)

    cands = []
    for method in (cv2.TM_CCORR_NORMED, cv2.TM_CCOEFF_NORMED):
        x = _match_masked(bg_gray, tpl_gray, mask, method)
        if x is not None:
            cands.append(x)
    c = _match_canny(bg, tpl)
    if c is not None:
        cands.append(c)
    d = _match_ddddocr(bg_bytes, blk_bytes)
    if d is not None:
        cands.append(d)

    sane = [x for x in cands if MIN_X <= x <= bg_w - tw]
    if sane:
        x = int(statistics.median(sane))
        print('[capcode] gap_x=%d candidates=%s' % (x, cands), flush=True)
        return x

    if len(cands) >= 2 and len(set(cands)) == 1:
        x = cands[0]
        print('[capcode] gap_x=%d (all-agree-out-of-range) candidates=%s' % (x, cands), flush=True)
        return x

    print('[capcode] FAIL candidates=%s bg_w=%d tpl_w=%d' % (cands, bg_w, tw), flush=True)
    return -1


# ==================== 算式识别 + 安全计算（AST 白名单，不用 eval） ====================
_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def safe_eval(expr):
    """安全求值算式字符串，只允许数字+四则运算+括号，返回 float"""
    if not expr:
        raise ValueError("empty expression")
    if re.search(r"[^0-9+\-*/%().^ \n\t]", expr):
        raise ValueError("illegal characters in expression")
    cleaned = re.sub(r"[^0-9+\-*/%().^ ]", "", expr)
    cleaned = cleaned.replace("^", "**")
    if not re.search(r"\d", cleaned):
        raise ValueError("no digits in expression")
    if len(cleaned) > 200:
        raise ValueError("expression too long")
    tree = ast.parse(cleaned, mode="eval")

    def _eval(node):
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float)):
                return node.value
            raise ValueError("non-numeric constant")
        if isinstance(node, ast.BinOp):
            op = _OPS.get(type(node.op))
            if op is None:
                raise ValueError("unsupported operator: %s" % type(node.op).__name__)
            return op(_eval(node.left), _eval(node.right))
        if isinstance(node, ast.UnaryOp):
            op = _OPS.get(type(node.op))
            if op is None:
                raise ValueError("unsupported unary op")
            return op(_eval(node.operand))
        raise ValueError("unsupported node: %s" % type(node).__name__)

    return _eval(tree.body)


def extract_expression(text, d_as_minus=False):
    """从 OCR 识别出的文本里提取算式（去掉多余字符，规范化运算符）
    含 ddddocr 常见字母/数字混淆容错：z→2, s→5, l→1, o→0, g→9, b→6, q→9
    d_as_minus=True 时把 d/D 当作减号（实测 "5d3" 其实是 5-3，减号常被读成 d）。
    注意：+ → t 这类运算符误读无法可靠映射（t 不唯一），只能靠模型本身
    """
    if not text:
        return None
    t = text.replace("（", "(").replace("）", ")").replace("，", ",")
    # 字母/数字混淆（算式中不应有这些字母，安全映射）
    t = re.sub(r"[zZ]", "2", t)
    t = re.sub(r"[sS]", "5", t)
    t = re.sub(r"[lI]", "1", t)
    t = re.sub(r"[Oo]", "0", t)
    t = re.sub(r"[gGqQ]", "9", t)
    t = re.sub(r"[bB]", "6", t)
    t = re.sub(r"[dD]", "-" if d_as_minus else "0", t)
    # 运算符误写
    t = re.sub(r"[xX×]", "*", t)
    t = re.sub(r"[÷]", "/", t)
    t = re.sub(r"[=＝]", "=", t)
    # + 被读成 t（最常见运算符误读；算式上下文安全，真算式不含字母 t）
    t = re.sub(r"[tT]", "+", t)
    expr = t.split("=")[0] if "=" in t else t
    expr = re.sub(r"[^0-9+\-*/%().^]", "", expr)
    # 等号常被读成末尾减号（12+34= → 12+34-），去掉末尾悬空运算符
    expr = expr.rstrip(r"\-+*/%^.")
    return expr.strip() or None


def extract_expression_candidates(text):
    """返回按可信度排序的去重候选表达式。

    d/D 既可能是数字 0 的误读，也可能是减号的误读，两种映射都试一遍；
    含二元运算符的排前面。调用方只采信含运算符的候选，纯数字(66/503)一律拒绝。
    """
    out = []
    for d_as_minus in (True, False):
        e = extract_expression(text, d_as_minus=d_as_minus)
        if e and e not in out:
            out.append(e)
    out.sort(key=lambda e: 0 if re.search(r"[+\-*/%^]", e) else 1)
    return out


@app.route('/capcode', methods=['POST'])
def capcode():
    try:
        data = request.get_json(force=True)
        sl = data.get('slidingImage') or data.get('slide_image') or ''
        bg = data.get('backImage') or data.get('bg_image') or ''
        result = _match_x(bg, sl)
        return jsonify({'result': result})
    except Exception as e:
        return jsonify({'result': -1, 'error': str(e)}), 400


@app.route('/slide', methods=['POST'])
def slide_route():
    try:
        data = request.get_json(force=True)
        sl = data.get('slidingImage') or data.get('slide_image') or ''
        bg = data.get('backImage') or data.get('bg_image') or ''
        return jsonify({'target_x': _match_x(bg, sl)})
    except Exception as e:
        return jsonify({'error': str(e)}), 400


@app.route('/slideComparison', methods=['POST'])
def slide_comparison():
    """xzxxn 兼容：纯 ddddocr slide_comparison"""
    try:
        data = request.get_json(force=True)
        sl = data.get('slidingImage') or data.get('slide_image') or ''
        bg = data.get('backImage') or data.get('bg_image') or ''
        if _ocr is None:
            return jsonify({'error': 'ddddocr unavailable'}), 500
        res = _ocr.slide_comparison(base64.b64decode(sl), base64.b64decode(bg))
        t = res.get('target') if isinstance(res, dict) else None
        return jsonify({'result': t[0] if isinstance(t, (list, tuple)) and t else t})
    except Exception as e:
        return jsonify({'error': str(e)}), 400


@app.route('/classification', methods=['POST'])
def classification():
    """图片文字识别"""
    try:
        data = request.get_json(force=True)
        image = data.get('image', '')
        if not image:
            return jsonify({'status': False}), 400
        if _ocr is None:
            return jsonify({'status': False, 'error': 'ddddocr unavailable'}), 500
        image_bytes = get_image_bytes(image)
        use_ranges = bool(data.get('ranges'))
        engine = _ocr_ranged if use_ranges else _ocr
        if engine is None:
            return jsonify({'status': False, 'error': 'ocr engine unavailable'}), 500
        result = engine.classification(image_bytes)
        return jsonify({'status': True, 'data': {'result': result},
                        'ranges': use_ranges})
    except Exception as e:
        print('[classification] error: %s' % e, flush=True)
        return jsonify({'status': False, 'error': str(e)}), 500


@app.route('/calculate', methods=['POST'])
def calculate():
    """算式OCR计算：识别图片中的算式并求值（AST 安全）

    2026-11-10 加固：
    - d/D 双候选：既可能是数字 0，也可能是被读错的减号(样本 "5d3" 实为 5-3)。
    - 运算符强校验：纯数字表达式(66 / 503，减号被吞)判为低置信，不再返回成功。
    - 响应新增 confidence / expression_candidates；显式传 expression 时信任调用方。
    兼容：成功时 status / result / expression / ocr_text 字段保持不变。
    """
    try:
        data = request.get_json(force=True) or {}
        explicit = bool(data.get('expression'))
        ocr_text = ''
        if explicit:
            candidates = [str(data['expression']).strip()]
        else:
            image = data.get('image', '')
            if not image:
                return jsonify({'status': False, 'error': 'need image or expression',
                                'confidence': 0}), 400
            if _ocr is None:
                return jsonify({'status': False, 'error': 'ddddocr unavailable',
                                'confidence': 0}), 500
            image_bytes = get_image_bytes(image)
            ocr_text = _ocr.classification(image_bytes)
            candidates = extract_expression_candidates(ocr_text)
        usable = list(candidates) if explicit else [
            e for e in candidates if re.search(r"[+\-*/%^]", e)]
        if not usable:
            return jsonify({'status': False,
                            'error': 'no binary operator in expression',
                            'ocr_text': ocr_text,
                            'expression_candidates': candidates,
                            'confidence': 0}), 200
        result, expr = None, None
        for cand in usable:
            try:
                result = safe_eval(cand)
                expr = cand
                break
            except Exception:
                continue
        if result is None:
            return jsonify({'status': False, 'error': 'no evaluable expression',
                            'ocr_text': ocr_text,
                            'expression_candidates': candidates,
                            'confidence': 0}), 200
        conf = 1.0 if explicit or len(usable) == 1 else 0.8
        resp = {'status': True, 'result': result, 'expression': expr,
                'confidence': conf, 'expression_candidates': candidates}
        if data.get('pre_result') or ocr_text:
            resp['ocr_text'] = ocr_text
        return jsonify(resp)
    except Exception as e:
        print('[calculate] error: %s' % e, flush=True)
        return jsonify({'status': False, 'error': str(e), 'confidence': 0}), 400


# ==================== 新增：detection / crop / select（xzxxn 兼容） ====================
@app.route('/detection', methods=['POST'])
def detection():
    """目标检测：返回图像上所有文字/图标的坐标位置"""
    try:
        data = request.get_json(force=True)
        image = data.get('image', '')
        if not image:
            return jsonify({'error': 'need image'}), 400
        if _det is None:
            return jsonify({'error': 'ddddocr det unavailable'}), 500
        image_bytes = get_image_bytes(image)
        poses = _det.detection(image_bytes)
        return jsonify({'result': poses})
    except Exception as e:
        print('[detection] error: %s' % e, flush=True)
        return jsonify({'error': str(e)}), 400


@app.route('/crop', methods=['POST'])
def crop():
    """图片分割：按 y_coordinate 切成上/下两半，返回 base64"""
    try:
        data = request.get_json(force=True)
        image = data.get('image', '')
        y = int(data.get('y_coordinate', 0))
        if not image:
            return jsonify({'error': 'need image'}), 400
        img = Image.open(io.BytesIO(get_image_bytes(image)))
        upper = img.crop((0, 0, img.width, y))
        lower = img.crop((0, y, img.width, img.height))
        return jsonify({'slidingImage': image_to_base64(upper),
                        'backImage': image_to_base64(lower)})
    except Exception as e:
        print('[crop] error: %s' % e, flush=True)
        return jsonify({'error': str(e)}), 400


@app.route('/select', methods=['POST'])
def select():
    """点选识别：检测所有目标框，逐个裁剪并 OCR 识别"""
    try:
        data = request.get_json(force=True)
        image = data.get('image', '')
        if not image:
            return jsonify({'error': 'need image'}), 400
        if _det is None or _ocr is None:
            return jsonify({'error': 'ddddocr unavailable'}), 500
        image_bytes = get_image_bytes(image)
        image_array = np.frombuffer(image_bytes, dtype=np.uint8)
        im = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
        bboxes = _det.detection(image_bytes)
        out = []
        for bbox in bboxes:
            x1, y1, x2, y2 = [int(v) for v in bbox]
            cropped = im[y1:y2, x1:x2]
            _, buffer = cv2.imencode('.png', cropped)
            img_b64 = base64.b64encode(buffer).decode('utf-8')
            result = _ocr.classification(base64.b64decode(img_b64))
            out.append({result: bbox})
        return jsonify({'result': out})
    except Exception as e:
        print('[select] error: %s' % e, flush=True)
        return jsonify({'error': str(e)}), 400


@app.route('/')
def hello_world():
    return 'API运行成功！'


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=7778)
