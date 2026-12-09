"""红绿灯检测 v3.3：结构判据（黑箱灯组 + 行结构），sp2 实车视频全程调优。

为什么不用 v3.1 的"亮度证据"：实车实测（sp2.mp4, 室外阳光）发现
  - 红色跑道地面的 S/V 和红灯镜片几乎一样高（S 150~250, V 120~210），
    单色块判据永远分不开"红地面/红塑料"和"红灯"；
  - 红灯镜片不管亮没亮都是 V≈175~210（阳光反射主导），亮度判不出"红灯亮"；
  - 绿灯亮 = 碎片小斑(V≈78, area<150) 变成 实心大斑(V≈123~134, area 560~770)
    —— 绿灯实心化才是可靠的"放行"判据。

架构（双通道）：
  1. 绿灯通道（放行判据）：实心圆形绿斑（面积/实心度/长宽比门槛），
     背景绿色足球场用 cx 门限 + 暗环门限排除。
  2. 红灯通道（等待判据）：黑箱内的圆形红斑——暗环证据（真灯嵌在黑箱里，
     地面红斑周围还是红地面）+ 长宽比 + 面积上限。
     红灯"亮不亮"不判（阳光反射分不出）；只要灯箱在场且绿灯未实心 → red。
  3. 行结构加分：红/黄/绿同排（cy 相近、水平相邻）→ 置信度提升。
  4. state：green（实心绿优先，绿灯阶段红灯镜片仍可见，绿优先保证放行）
     > red（灯箱在场） > unknown。
  5. triggered = 灯宽占画面比 >= lamp_width_ratio 或 GPIO 光电过线。
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import cv2
import numpy as np

from common import Detection, SignalState

try:
    from vision.common import distance_from_bbox
except ImportError:  # 兜底
    def distance_from_bottom_px(y_bottom_px: float, height_px: float) -> float:
        return -1.0

# ---- 默认阈值（cfg 的 signal 段可覆盖） ----
# 候选掩码
RED_S = 80            # 红斑饱和度下限
RED_V = 100           # 红斑亮度下限
GREEN_S = 70          # 绿斑饱和度下限
GREEN_V = 60          # 绿斑亮度下限（实车实测绿灯 V≈123~134，龙门架阴影下更暗）
AMBER_S = 120
AMBER_V = 120
# 几何门限（相对画面）
MIN_AREA = 0.0003     # 最小面积比（远灯 ~25px@320x240 也能进）
MAX_AREA = 0.15       # 最大面积比（近灯 900px@320x240；地面巨块 9000px+ 被排除）
ASPECT_MIN, ASPECT_MAX = 0.60, 1.8   # 灯是圆的；实测真灯 aspect 0.73~1.44，
                                     # 行人竖长背包 0.53、影子竖条被排除（sp2 67s 误报源）
FILL_MIN = 0.40       # bbox 填充率（圆形斑填充高）
CY_MIN, CY_MAX = 0.02, 0.68         # 灯箱在画面上部（近时 y→0）到中部
CX_MIN, CX_MAX = 0.12, 0.70         # 红灯居中（实测 cx 0.26~0.50）；
                                    # 红色机器人 cx≈0.72 排除（图4 误报源）
CX_MIN_GREEN = 0.18                  # 绿灯更收紧：背景足球场/树丛在画面两侧（sp2 12s 误报源）
CX_MAX_GREEN = 0.72
EDGE_MARGIN = 0.05    # 真灯永不贴画面左右边缘（贴边 = 背景场/树丛）
# 结构证据
DARK_V = 70           # 暗环判黑的亮度上限
RING_DARK_MIN = 0.12  # 斑周围环内暗像素占比下限（真灯周围是黑箱）
TOP_DARK_MIN = 0.10   # 斑正上方暗占比下限（真灯上方是黑箱顶；
                      #   行人背包上方是白衣/挡板物件上方是天空——sp2 67s/116s 误报源）
GREEN_MIN_AREA = 0.0045  # 绿灯"实心"面积比（320x240 约 350px；未亮绿灯碎片 <150px）
GREEN_SOLID = 0.45    # 绿灯实心度下限
GREEN_LIT_V = 95      # 绿灯"点亮"亮度下限：亮绿 Vmean 107~134（sp2），未亮镜片 79（sp）
CORE_DENSITY_LIT = 0.03   # 红灯点亮：bbox 内 V>=240 占比（亮红 4.5%~12.6%，未亮反光 1.8%）
CORE_DENSITY_MAX = 0.50   # 整片均匀高亮的纯色块（红布/红球/红机器人，实测~0.78）不是 LED 灯芯，
                          # 真实亮红灯仅 4.5%~12.6%，留 4 倍余量
ROW_DY = 0.06         # 行结构：红绿灯 cy 差上限
PAIR_DX = (0.05, 0.40)  # 行结构：红绿灯水平间距范围
# 距离门
LAMP_WIDTH_RATIO = 0.10   # 灯宽占画面 >= 此值 => 几乎走到龙门架正下方。
                          # 注意：sp2 实测刹停点灯宽仅 0.03~0.05，行红棕背包可达 0.056——
                          # 视觉触发只做兜底，精准刹停以 GPIO 光电过线为准

# ---- 箱级结构验证（StrictDetector 融合版：黑箱灯箱 + 横排彩灯） ----
# 用户在 sp2 上实测：前 43s 零误报，44~57s 命中，宽度随距离单调增长；
# 但单帧会闪断（47~48s / 51~52s 整秒漏检），所以只作为灯级检测的"补漏+距离"通道，
# 不参与绿灯放行判据（未亮绿灯镜片饱和度也可能过彩色门，防 sp 32s 教训）。
BOARD_V_MAX = 65          # 黑箱亮度上限
BOARD_ASPECT_MIN, BOARD_ASPECT_MAX = 1.8, 4.8   # 黑箱是横条
BOARD_EXTENT_MIN = 0.55   # 黑箱填充率
BOARD_TILT_MAX = 20.0     # 黑箱倾斜角上限
BOARD_DARK_MIN = 0.45     # bbox 内暗像素占比下限
BOARD_MIN_W = 0.015       # 黑箱最小宽度（占画面）
BOARD_LAMP_AREA = 0.015   # 彩灯面积占黑箱比下限
BOARD_X1, BOARD_X2 = 0.20, 0.80   # 黑箱 ROI 左右收窄（防树丛）
BOARD_Y2 = 0.75           # 黑箱 ROI 底部（地面黑块排除）
BOARD_Y_DIFF = 0.30       # 横排灯 cy 差上限（占箱高）


def _read_int(path: str) -> float:
    if not path:
        return -1.0
    try:
        with open(path, "r", encoding="ascii") as f:
            return float(int(f.read().strip()))
    except Exception:
        return -1.0


class _Blob:
    __slots__ = ("x", "y", "w", "h", "area", "fill", "aspect", "vmean", "cx", "cy")

    def __init__(self, x, y, w, h, area, vmean):
        self.x, self.y, self.w, self.h = x, y, w, h
        self.area = area
        self.vmean = vmean
        self.fill = area / float(w * h) if w * h > 0 else 0.0
        self.aspect = w / float(h) if h > 0 else 99.0
        self.cx = (x + w / 2.0)
        self.cy = (y + h / 2.0)


def _blobs_of(mask: np.ndarray, V: np.ndarray, h: int, w: int,
              cx_min: float, cx_max: float) -> List[_Blob]:
    m = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out: List[_Blob] = []
    min_area = MIN_AREA * w * h
    max_area = MAX_AREA * w * h
    for c in contours:
        a = cv2.contourArea(c)
        if a < min_area or a > max_area:
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        if bh <= 0:
            continue
        b = _Blob(x, y, bw, bh, a, float(V[y:y + bh, x:x + bw][mask[y:y + bh, x:x + bw] > 0].mean())
                  if (mask[y:y + bh, x:x + bw] > 0).any() else 0.0)
        # 几何门限：圆形 + 位置
        if not (ASPECT_MIN <= b.aspect <= ASPECT_MAX):
            continue
        if b.fill < FILL_MIN:
            continue
        cy, cx = b.cy / h, b.cx / w
        if not (CY_MIN <= cy <= CY_MAX) or not (cx_min <= cx <= cx_max):
            continue
        # 真灯永不贴画面左右边缘（贴边 = 背景足球场/树丛/镜头边缘杂物）
        if x < EDGE_MARGIN * w or (x + bw) > (1.0 - EDGE_MARGIN) * w:
            continue
        out.append(b)
    return out


def _ring_dark_ratio(V: np.ndarray, b: _Blob, h: int, w: int) -> float:
    """斑 bbox 外扩 50% 的环内暗像素占比：真灯周围是黑箱，地面红斑周围是红地面。"""
    mx, my = max(2, int(b.w * 0.5)), max(2, int(b.h * 0.5))
    x0, x1 = max(0, b.x - mx), min(w, b.x + b.w + mx)
    y0, y1 = max(0, b.y - my), min(h, b.y + b.h + my)
    if (x1 - x0) * (y1 - y0) <= b.w * b.h:
        return 0.0
    region = V[y0:y1, x0:x1]
    dark = (region < DARK_V).astype(np.float32)
    inner = dark[max(0, b.y - y0):b.y + b.h - y0, max(0, b.x - x0):b.x + b.w - x0]
    inner_sum = float(inner.sum())
    return (float(dark.sum()) - inner_sum) / float(dark.size - inner.size + 1e-6)


def _top_dark_ratio(V: np.ndarray, b: _Blob, h: int, w: int) -> float:
    """斑正上方的暗占比（能测多少测多少）。真灯上方是黑箱顶；
    行人红背包上方是白衣、挡板红物件上方是天空——都亮，排除。
    注意：灯箱贴近镜头时绿灯正上方是天空/白横杆（sp2 实测 top≈0.03），
    所以本检查只对明显低于画面顶边（y>=0.15h，即地面杂物区）的斑启用，
    贴顶的斑由 aspect/cx 门负责——调用方控制。"""
    if b.y <= 1:
        return 1.0
    band_h = max(2, int(b.h * 0.6))
    y0 = max(0, b.y - band_h)
    band = V[y0:b.y, max(0, b.x - b.w // 4):min(w, b.x + b.w + b.w // 4)]
    if band.size == 0:
        return 1.0
    return float((band < DARK_V).mean())


def _struct_top_ok(V: np.ndarray, b: _Blob, h: int, w: int) -> bool:
    """顶暗带门：只查画面中下部（y>=0.15h）的斑——地面杂物上方是亮的地/天/白衣；
    避免误杀贴近镜头、上方露出天空的真灯（sp2 49.5~54.5s 实测 top≈0.03）。
    暗环检查由调用方完成。"""
    if b.y < int(0.15 * h):
        return True
    return _top_dark_ratio(V, b, h, w) >= TOP_DARK_MIN


def _row_confirmed(reds: List[_Blob], greens: List[_Blob], h: int, w: int) -> bool:
    """行结构：红左绿右、cy 相近、水平间距合理 => 同一个灯箱。"""
    for r in reds:
        for g in greens:
            if abs(r.cy - g.cy) / h > ROW_DY:
                continue
            dx = (g.cx - r.cx) / w
            if PAIR_DX[0] <= dx <= PAIR_DX[1]:
                return True
    return False


def _core_density(V: np.ndarray, b: _Blob, h: int, w: int) -> float:
    """bbox 内 V>=240（饱和亮芯）占比。点亮的 LED 灯芯是饱和光点（sp 实测
    亮红 4.5%~12.6%、未亮红镜片反光 1.8%、未亮黄/绿 0%）——红灯"点亮"判据。"""
    x0, y0 = max(0, b.x), max(0, b.y)
    x1, y1 = min(w, b.x + b.w), min(h, b.y + b.h)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    roi = V[y0:y1, x0:x1]
    return float((roi >= 240).mean())


def _amber_core_ratio(Hc: np.ndarray, S: np.ndarray, V: np.ndarray, b: _Blob,
                      red_pixels: int, h: int, w: int) -> float:
    """bbox 内橙色（H14~36）占比相对红掩码像素。黄灯镜片 = 红边环 + 橙色芯
    （sp.mp4 32s 实测误报源）；真红灯芯是红/白，不含大片橙色。"""
    x0, y0 = max(0, b.x), max(0, b.y)
    x1, y1 = min(w, b.x + b.w), min(h, b.y + b.h)
    if x1 <= x0 or y1 <= y0 or red_pixels <= 0:
        return 0.0
    roi_h, roi_s, roi_v = Hc[y0:y1, x0:x1], S[y0:y1, x0:x1], V[y0:y1, x0:x1]
    amber = ((roi_h >= 14) & (roi_h <= 36) & (roi_s >= 100) & (roi_v >= 90)).sum()
    return float(amber) / float(red_pixels)


def _board_colors(Hc: np.ndarray, S: np.ndarray, V: np.ndarray,
                  x: int, y: int, bw: int, bh: int) -> str:
    """黑箱内横排彩灯验证：>=2 个不贴边的彩色灯斑且近似同排 -> 返回颜色串（如 RYG）。"""
    lamps = []
    specs = (
        ("R", ((Hc <= 10) | (Hc >= 160)) & (S >= 80) & (V >= 50)),
        ("Y", (Hc >= 10) & (Hc <= 35) & (S >= 80) & (V >= 50)),
        ("G", (Hc >= 35) & (Hc <= 90) & (S >= 80) & (V >= 50)),
    )
    for name, m in specs:
        mm = m[y:y + bh, x:x + bw]
        if mm.size == 0:
            continue
        contours, _ = cv2.findContours((mm.astype(np.uint8)) * 255,
                                       cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        c = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(c)
        if area <= bw * bh * BOARD_LAMP_AREA:
            continue
        lx, ly, lw, lh = cv2.boundingRect(c)
        if lx <= 2 or ly <= 2 or lx + lw >= bw - 2 or ly + lh >= bh - 2:
            continue
        lamps.append((lx + lw / 2.0, ly + lh / 2.0, name))
    if len(lamps) >= 2:
        ys = [t[1] for t in lamps]
        if max(ys) - min(ys) < bh * BOARD_Y_DIFF:
            return "".join(t[2] for t in lamps)
    return ""


def _board_evidence(image: np.ndarray, Hc: np.ndarray, S: np.ndarray, V: np.ndarray,
                    h: int, w: int, cfg: Optional[dict] = None):
    """黑箱灯箱检测：横条黑箱（暗、横长、填充高、不斜）+ 箱内横排彩灯。
    返回 (w_ratio, colors, cx, cy) 或 None。cx/cy 为相对画面坐标。"""
    # 2026-11-20：阈值可配，默认 110（原写死 65）。
    #   实车 1.3m 实测：灯箱是亮面上的**深灰黑板**，320x240 下 V≈75~105，
    #   用 65 时整块被漏掉（暗框候选 0 个）。改 110 后框 (117,21,65x29)
    #   asp=2.2 ext=0.61 通过，箱内横排灯识别出 RY，board_w=0.203。
    _vmax = int((cfg or {}).get("signal_board_vmax", 110))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    _, bmask = cv2.threshold(gray, _vmax, 255, cv2.THRESH_BINARY_INV)
    roi = np.zeros_like(bmask)
    x1, x2 = int(w * BOARD_X1), int(w * BOARD_X2)
    roi[0:int(h * BOARD_Y2), x1:x2] = 255
    bmask = cv2.bitwise_and(bmask, roi)
    bmask = cv2.morphologyEx(bmask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    bmask = cv2.morphologyEx(bmask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(bmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    for c in contours:
        bx, by, bw2, bh2 = cv2.boundingRect(c)
        if bw2 < BOARD_MIN_W * w or bh2 < 10:
            continue
        area = cv2.contourArea(c)
        if area <= 0:
            continue
        aspect = bw2 / float(bh2)
        if not (BOARD_ASPECT_MIN <= aspect <= BOARD_ASPECT_MAX):
            continue
        extent = area / float(bw2 * bh2)
        if extent < BOARD_EXTENT_MIN:
            continue
        (_, _), _, ang = cv2.minAreaRect(c)
        a = ang % 90.0
        tilt = abs(a - 90.0 if a > 45.0 else a)
        if tilt > BOARD_TILT_MAX:
            continue
        dark_r = float(bmask[by:by + bh2, bx:bx + bw2].mean()) / 255.0
        if dark_r < BOARD_DARK_MIN:
            continue
        colors = _board_colors(Hc, S, V, bx, by, bw2, bh2)
        if not colors:
            continue
        if best is None or bw2 * bh2 > best[0]:
            best = (bw2 * bh2, bw2 / float(w), colors,
                    (bx + bw2 / 2.0) / w, (by + bh2 / 2.0) / h)
    if best is None:
        return None
    return best[1], best[2], best[3], best[4]


def detect_signal(image: np.ndarray, cfg: Optional[dict] = None) -> Tuple[List[Detection], SignalState]:
    cfg = cfg or {}
    if image is None or image.size == 0:
        return [], SignalState()

    h, w = image.shape[:2]
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # =========================================
    # ⚠ 2026-11-14 删掉"黄金绿灯"快速通道
    # =========================================
    # 旧版在 ROI 里找 S>=120/V>=120 的绿色，面积 >0.5% 就直接 return green，
    # 注释写着"无视一切黑框和红灯"。室外跑道两侧有草坪/树，实测 sp.mp4
    # 红灯亮着的 30s 仍然 85% 的帧返回 green —— 状态机会直接闯红灯。
    # 绿灯判断统一走下面的"灯级结构 + 实心/亮度"判据，以及末尾的受限兜底。

    # =========================================
    # 下面是原有的红灯/黑框逻辑
    # =========================================
    Hc, S, V = cv2.split(hsv)
    Hc, S, V = cv2.split(hsv)

    red_mask = (((Hc <= 13) | (Hc >= 163)) & (S >= RED_S) & (V >= RED_V)).astype(np.uint8) * 255
    # 绿灯亮度下限随场景自适应：正常光 median≈177 -> 封顶 60 与旧值一致；
    # 暗光 median≈72 -> 40（实测暗光绿灯 V≈44）；"实心大斑"面积门仍然守着，
    # 未亮绿灯的碎片斑不会因为门槛降低而误放行
    green_v = int(min(GREEN_V, max(40, float(np.median(image[:, :, 1])) * 0.55)))
    green_mask = ((Hc >= 38) & (Hc <= 95) & (S >= GREEN_S) & (V >= green_v)).astype(np.uint8) * 255
    amber_mask = ((Hc >= 15) & (Hc <= 36) & (S >= AMBER_S) & (V >= AMBER_V)).astype(np.uint8) * 255

    reds = _blobs_of(red_mask, V, h, w, CX_MIN, CX_MAX)
    greens = _blobs_of(green_mask, V, h, w, CX_MIN_GREEN, CX_MAX_GREEN)
    ambers = _blobs_of(amber_mask, V, h, w, CX_MIN, CX_MAX)

    # ---- 结构证据：暗环（黑箱灯箱）+ 顶暗带（仅画面中下部的斑） ----
    # 保留 (斑, 暗环比) 用于"结构分"择优，而不是取面积最大——
    # 图4 实测：真灯 ring=0.74/fill=0.93，红色机器人 ring=0.69/fill=0.84
    red_mask_bool = red_mask > 0
    reds_raw = []
    for b in reds:
        px = int(red_mask_bool[max(0, b.y):b.y + b.h, max(0, b.x):b.x + b.w].sum())
        # 黄灯镜片的红边环：bbox 内橙色芯占比高 -> 不是红灯，排除
        if _amber_core_ratio(Hc, S, V, b, px, h, w) > 0.30:
            continue
        reds_raw.append((b, _ring_dark_ratio(V, b, h, w)))
    reds = [x for x in reds_raw
            if x[1] >= RING_DARK_MIN and _struct_top_ok(V, x[0], h, w)
            and _core_density(V, x[0], h, w) <= CORE_DENSITY_MAX]
    greens_raw = [(b, _ring_dark_ratio(V, b, h, w)) for b in greens]
    greens = [x for x in greens_raw if x[1] >= RING_DARK_MIN and _struct_top_ok(V, x[0], h, w)]

    # ---- 绿灯"实心化 + 亮度"判据（放行） ----
    # sp.mp4 32s 教训：近距离未亮绿灯镜片也是实心大斑（Vmean=79），
    # 只看面积会误放行；亮绿灯 Vmean>=107（sp2 实测），用 95 分界
    lit_greens = [x for x in greens
                  if x[0].area >= GREEN_MIN_AREA * w * h and x[0].fill >= GREEN_SOLID
                  and x[0].vmean >= GREEN_LIT_V]
    # ---- 红灯"点亮"判据（LED 饱和芯密度） ----
    lit_red = any(_core_density(V, b, h, w) >= CORE_DENSITY_LIT for b, _ in reds)
    row_pair = _row_confirmed([b for b, _ in reds], [b for b, _ in greens], h, w)

    # ---- 组装输出 ----
    def to_det(b: _Blob, label: str, conf: float) -> Detection:
        return Detection(label=label, cx=b.cx / w, cy=b.cy / h, w=b.w / float(w),
                         h=b.h / float(h), area_ratio=b.area / float(w * h),
                         distance_m=-1.0, confidence=float(min(1.0, conf)))

    dets: List[Detection] = []
    # 结构分择优（暗环 + 填充率），不是面积最大——见上方图4 注释
    red_best = max(reds, key=lambda x: x[1] + x[0].fill, default=None)
    green_best = max(lit_greens, key=lambda x: x[1] + x[0].fill, default=None)
    red_b = red_best[0] if red_best else None
    green_b = green_best[0] if green_best else None
    if red_b is not None:
        conf = 0.75 if row_pair else 0.55
        dets.append(to_det(red_b, "signal_red", conf))
    if green_b is not None:
        conf = 0.85 if row_pair else 0.70
        dets.append(to_det(green_b, "signal_green", conf))

    # ---- 状态决策：绿放行需要"亮且红未亮"（防未亮镜片误放行闯红灯） ----
    # sp.mp4 32s 教训：红灯亮时近距离未亮绿灯镜片呈实心大斑，旧逻辑误判 green。
    # 2026-11-14 复测 sp：红灯亮(30s) 时 state 连续输出 green 2553 帧，
    # 因为这里被改成"只要 green_b 存在就 green"，把上面的判据架空了。
    # 改回：红灯有饱和 LED 芯(lit_red) 时红灯优先；绿灯只在"亮且红未亮"时放行。
    if green_b is not None and not lit_red:
        state = "green"
    elif red_b is not None or lit_red:
        state = "red"
    else:
        state = "unknown"

    # ---- 箱级结构验证（StrictDetector 融合）：补灯级漏帧 + 更早的距离证据 ----
    # 只补红灯证据；绿灯放行判据（实心化+亮度）不被箱级结果影响。
    # 注意：lamp_w/triggered 保持灯级语义不变——黑箱比灯组宽得多，
    # 混进去会让既有状态机的蠕行/触发门提前太早误动作。
    board_w = 0.0
    board = _board_evidence(image, Hc, S, V, h, w, cfg)
    if board is not None:
        board_w, board_colors, board_cx, board_cy = board
        if "R" in board_colors and state != "green":
            if red_b is None:
                # 灯级漏检但黑箱+横排灯结构在场：用黑箱框发 signal_red
                dets.append(Detection(label="signal_red", cx=board_cx, cy=board_cy,
                                      w=board_w, h=board_w / 3.0, area_ratio=board_w / 3.0,
                                      distance_m=-1.0, confidence=0.60))
            if state == "unknown":
                state = "red"

    # ---- 距离门：灯组宽度（红+绿同排时用整组宽度更准） ----
    lamp_w = 0.0
    if row_pair and red_b is not None and green_b is not None:
        lamp_w = (green_b.x + green_b.w - red_b.x) / float(w)
    else:
        for b in (red_b, green_b):
            if b is not None:
                lamp_w = max(lamp_w, b.w / float(w))
    lamp_ratio = float(cfg.get("lamp_width_ratio", LAMP_WIDTH_RATIO))
    triggered = bool(lamp_w >= lamp_ratio) or _read_int(cfg.get("trigger_gpio", "")) > 0
    countdown = _read_int(cfg.get("countdown_gpio", ""))


    # =========================================
    # 绿灯兜底：已关闭（2026-11-14）
    # =========================================
    # 旧兜底在画面上半部分找绿色，树/草坪占 >0.2% 就判 green：
    # sp.mp4 全程 85% 帧 green、sp2_fixed 全程 green，等于"永远绿灯"。
    # 结构通道本身能检出 sp2_fixed 45~57s 的绿灯（signal_green 184 帧），
    # 不再需要这条靠环境绿植也能触发的兜底。

    return dets, SignalState(state=state, countdown=countdown, triggered=triggered,
                             lamp_w=lamp_w, board_w=board_w)





# ---------------------------------------------------------------- 实车验证版 lite 通道
# 来源：run_live_early_avoid.py 实车跑通的红绿灯方案。与上面的"灯斑+结构验证"
# 是两条完全不同的路子，互不干扰，由 pipeline 的 signal_mode 选择：
#   struct(默认历史行为) = 找红/绿灯斑 + 暗环/顶带/结构分
#   lite(实车效果好)      = 绿灯优先(饱和绿密度) + 红灯不判灯色，
#                            只用黑箱/红块的宽度做距离量，过灯后闩锁关闭检测
LITE_GREEN_LO = (35, 120, 120)
LITE_GREEN_HI = (90, 255, 255)
LITE_GREEN_DENSITY = 0.005     # 饱和绿像素占 ROI 比例
LITE_BLACK_V = 85              # 黑箱灰度上限
LITE_BOX_ASPECT = (1.2, 6.0)   # 黑箱长宽比
LITE_BOX_FILL = 0.25
LITE_RATIO_RANGE = (0.02, 0.70)
LITE_RED_ASPECT = (0.5, 3.0)   # 远距红块长宽比
LITE_FAR_RATIO = 0.20          # 黑箱还远时才补红块检测


def detect_signal_lite(image: np.ndarray, cfg: Optional[dict] = None) -> Tuple[List[Detection], SignalState]:
    """实车验证的红绿灯检测：绿灯优先 + 灯箱宽度距离门。

    返回 (dets, SignalState)：
      state="green"  绿灯放行（饱和绿面积过阈值，不再看红灯）
      state="red"    见到黑箱/红块，board_w=框宽占比（状态机据此减速/刹停）
      state="unknown" 没见到灯
    `board_w` 与 struct 版同义，直接喂状态机 _vision_dist_w()，无需改状态机。
    """
    if image is None or image.size == 0:
        return [], SignalState()
    h, w = image.shape[:2]
    x1, x2 = int(w * 0.10), int(w * 0.90)
    y1, y2 = int(h * 0.10), int(h * 0.90)
    roi = image[y1:y2, x1:x2]
    rh, rw = roi.shape[:2]
    if rh < 10 or rw < 10:
        return [], SignalState()

    cfg = cfg or {}
    green_density = float(cfg.get("lite_green_density", LITE_GREEN_DENSITY))
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    # 场地自适应：红色塑胶跑道的地面本身就是大片红，会把"红块补充"通道
    # 整片误判成红灯。浅色/灰色地面不触发此门，实车行为完全不变。
    lower_roi = hsv[int(rh * 0.55):, :]
    red_all = (cv2.inRange(lower_roi, np.array((0, 100, 60), np.uint8),
                           np.array((10, 255, 255), np.uint8))
               + cv2.inRange(lower_roi, np.array((160, 100, 60), np.uint8),
                             np.array((180, 255, 255), np.uint8)))
    red_ground = cv2.countNonZero(red_all) > lower_roi.size * 0.25

    # ---- 1) 绿灯优先：饱和绿够面积就放行；只认画面上半（灯箱位置），
    #      避免地面绿色杂物/反光误判成绿灯（sp2 实测会提前触发过灯闩锁）。
    green_roi = hsv[:int(rh * 0.55), :]
    m_g = cv2.inRange(green_roi, np.array(LITE_GREEN_LO, np.uint8),
                      np.array(LITE_GREEN_HI, np.uint8))
    kg = max(3, int(round(15 * w / 640.0)) | 1)
    m_g = cv2.morphologyEx(m_g, cv2.MORPH_CLOSE, np.ones((kg, kg), np.uint8))
    green_px = cv2.countNonZero(m_g)
    # 大片绿（树/绿幕/背景）不是绿灯：实车绿灯只是小灯斑，不会占满 ROI
    if 0 < green_px < rw * rh * 0.25 and green_px > rw * rh * green_density:
        cnts, _ = cv2.findContours(m_g, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            c = max(cnts, key=cv2.contourArea)
            gx, gy, gw, gh = cv2.boundingRect(c)
            ratio = gw / float(w)
            det = Detection(label="signal_green",
                            cx=(gx + x1 + gw / 2.0) / w, cy=(gy + y1 + gh / 2.0) / h,
                            w=ratio, h=gh / float(h), area_ratio=gw * gh / float(w * h),
                            distance_m=-1.0, confidence=0.90)
            return [det], SignalState(state="green", lamp_w=ratio, board_w=ratio)
        return [], SignalState(state="green")

    # ---- 2) 非绿灯：找黑箱（横向暗条），用宽度当距离量 ----
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (7, 7), 0)
    _, mb = cv2.threshold(gray, int(cfg.get("lite_black_v", LITE_BLACK_V)),
                          255, cv2.THRESH_BINARY_INV)
    kc = max(3, int(round(15 * w / 640.0)) | 1)
    mb = cv2.morphologyEx(mb, cv2.MORPH_CLOSE, np.ones((kc, kc), np.uint8))
    best_ratio, best_box = 0.0, None
    cnts, _ = cv2.findContours(mb, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in cnts:
        bx, by, bw, bh = cv2.boundingRect(cnt)
        if bh <= 0:
            continue
        ratio = bw / float(w)
        aspect = bw / float(bh)
        fill = cv2.contourArea(cnt) / float(bw * bh)
        if not (LITE_RATIO_RANGE[0] < ratio < LITE_RATIO_RANGE[1]
                and LITE_BOX_ASPECT[0] < aspect < LITE_BOX_ASPECT[1]
                and fill > LITE_BOX_FILL and ratio > best_ratio):
            continue
        # 黑箱里必须有横排彩灯（R/Y/G 至少一个色斑），否则只是柜子/阴影/横条。
        # 你的实车脚本靠干净场地省掉这一步；sp2 场地会整片误报，必须加。
        inner = hsv[by:by + bh, bx:bx + bw]
        has_lamp = False
        for lo, hi in (((0, 150, 100), (10, 255, 255)),
                       ((160, 150, 100), (180, 255, 255)),
                       ((35, 120, 120), (90, 255, 255)),
                       ((10, 120, 100), (35, 255, 255))):
            mm = cv2.inRange(inner, np.array(lo, np.uint8), np.array(hi, np.uint8))
            if cv2.countNonZero(mm) > bw * bh * 0.01:
                has_lamp = True
                break
        if not has_lamp:
            continue
        best_ratio, best_box = ratio, (bx + x1, by + y1, bw, bh)

    # ---- 3) 灯还远时补红块（避免远处黑箱太小抓不到） ----
    # 红底跑道上禁用：地面本身就是红的，补红块会整片误报
    if best_ratio < LITE_FAR_RATIO and not red_ground:
        m_r = (cv2.inRange(hsv, np.array((0, 150, 100), np.uint8),
                           np.array((10, 255, 255), np.uint8))
               + cv2.inRange(hsv, np.array((160, 150, 100), np.uint8),
                             np.array((180, 255, 255), np.uint8)))
        kr = max(3, int(round(25 * w / 640.0)) | 1)
        m_r = cv2.morphologyEx(m_r, cv2.MORPH_CLOSE, np.ones((kr, kr), np.uint8))
        cnts_r, _ = cv2.findContours(m_r, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in cnts_r:
            bx, by, bw, bh = cv2.boundingRect(cnt)
            if bh <= 0:
                continue
            ratio = bw / float(w)
            aspect = bw / float(bh)
            if ratio > best_ratio and LITE_RED_ASPECT[0] < aspect < LITE_RED_ASPECT[1]:
                best_ratio, best_box = ratio, (bx + x1, by + y1, bw, bh)

    if best_box is None:
        return [], SignalState()
    bx, by, bw, bh = best_box
    det = Detection(label="signal_red",
                    cx=(bx + bw / 2.0) / w, cy=(by + bh / 2.0) / h,
                    w=best_ratio, h=bh / float(h), area_ratio=bw * bh / float(w * h),
                    distance_m=-1.0, confidence=0.85)
    return [det], SignalState(state="red", lamp_w=best_ratio, board_w=best_ratio)
