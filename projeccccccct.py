# -*- coding: utf-8 -*-
# 필요 패키지: pip install opencv-python mediapipe ultralytics pillow google-genai
# Gemini API 키 설정 (무료 발급: aistudio.google.com)
# Windows CMD:   set GEMINI_API_KEY=여기에키입력
# PowerShell:    $env:GEMINI_API_KEY="여기에키입력"
import cv2
import numpy as np
import math
import os
import time
import json
import threading
from collections import deque, Counter
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

try:
    from google import genai
    from google.genai import types
    _GEMINI_OK = True
except ImportError:
    _GEMINI_OK = False

# ── 설정 ──────────────────────────────────────────────────────────────────
THIRDS_THRESHOLD = 120    # 삼분할 교차점 허용 거리(px)
ANGLE_THRESHOLD  = 9.0   # 고개 기울기 임계값(도)
BACKLIGHT_THRESH = 65    # 역광 판단 밝기 차이
EDGE_MARGIN      = 0.06  # 가장자리 여백 비율
MAIN_RATIO       = 0.45  # 메인 피사체 최소 크기 비율
MIN_PERSON_AREA  = 4000
YOLO_CONF        = 0.40
YOLO_INTERVAL    = 3     # YOLO 실행 간격(프레임)
LOOK_THRESHOLD   = 0.08  # 리드룸 판단 얼굴 방향 임계값
PITCH_THRESHOLD  = 0.12  # 카메라 상하 각도
EAR_THRESHOLD    = 0.20  # 눈 감김 판단 EAR 임계값 (0.20 미만이면 감은 것으로 판정)
MODES              = ["인물", "음식", "풍경"]  # P키로 순환
AUTO_CAPTURE_SCORE = 85  # 자동 캡처 발동 최소 점수
AUTO_CAPTURE_HOLD  = 3.0 # 조건 유지 필요 시간(초)
FLASH_DURATION     = 1.5 # "저장됨" 플래시 메시지 표시 시간(초)
GOLDEN_RATIO       = (1.0 + math.sqrt(5.0)) / 2.0
# 스크립트 파일 위치 기준으로 captures 폴더 경로 결정
CAPTURE_DIR      = r"D:\경희대학교\HYPER\1학기 opencv 프로젝트\captures"
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")   # 환경변수에서 읽기
# 전역 클라이언트 — 매 호출마다 새로 생성하지 않도록 모듈 로드 시 1회 생성
_gemini_client = genai.Client(api_key=GEMINI_API_KEY) if (_GEMINI_OK and GEMINI_API_KEY) else None
CLAUDE_INTERVAL  = 30    # Gemini API 호출 간격(프레임)
FONT_PATH        = "C:/Windows/Fonts/malgun.ttf"

FOOD_ITEMS = {"cake","cup","donut","pizza","sandwich","banana","apple",
              "wine glass","bowl","hot dog","orange","broccoli","carrot"}
COZY_ITEMS = FOOD_ITEMS | {"potted plant","book","vase","teddy bear"}

KOREAN_LABELS = {
    "cake":"케이크","cup":"컵","donut":"도넛","pizza":"피자",
    "sandwich":"샌드위치","bottle":"병","banana":"바나나","apple":"사과",
    "orange":"오렌지","broccoli":"브로콜리","carrot":"당근",
    "hot dog":"핫도그","wine glass":"와인잔","fork":"포크",
    "knife":"칼","spoon":"숟가락","bowl":"그릇",
    "chair":"의자","dining table":"테이블","couch":"소파",
    "bed":"침대","potted plant":"화분","sink":"싱크대",
    "laptop":"노트북","mouse":"마우스","keyboard":"키보드",
    "cell phone":"스마트폰","remote":"리모컨","tv":"TV",
    "monitor":"모니터","microwave":"전자레인지","oven":"오븐",
    "refrigerator":"냉장고","toaster":"토스터",
    "umbrella":"우산","handbag":"가방","backpack":"배낭",
    "tie":"넥타이","suitcase":"여행가방",
    "book":"책","clock":"시계","vase":"화병","scissors":"가위",
    "toothbrush":"칫솔","hair drier":"헤어드라이기",
    "bench":"벤치","sports ball":"공","teddy bear":"인형",
    "bird":"새","cat":"고양이","dog":"강아지","horse":"말",
    "cow":"소","elephant":"코끼리","bear":"곰",
    "bicycle":"자전거","car":"자동차","motorcycle":"오토바이",
    "airplane":"비행기","bus":"버스","train":"기차",
    "truck":"트럭","boat":"보트","toilet":"변기","straw":"빨대"
}

DRINK_CLASSES = {"cup":"컵","wine glass":"와인잔","bottle":"병",
                 "toothbrush":"칫솔","cell phone":"스마트폰"}

EMOTION_KR = {
    "angry":"화남","disgust":"혐오","fear":"두려움",
    "happy":"행복","sad":"슬픔","surprise":"놀람","neutral":"무표정",
}

# 표정별 이모지 / 색상(BGR) / 한마디 코멘트
EMOTION_INFO = {
    "happy":   {"emoji":"😄","color":(60, 200,  60),"comment":"환한 미소가 빛나요!"},
    "surprise":{"emoji":"😲","color":(235,200, 100),"comment":"생동감 넘치는 표정!"},
    "neutral": {"emoji":"😐","color":(160,160, 160),"comment":"자연스러운 무표정"},
    "sad":     {"emoji":"😢","color":(  0,165, 255),"comment":"살짝 슬퍼 보여요"},
    "angry":   {"emoji":"😠","color":( 60, 60, 255),"comment":"강렬한 눈빛!"},
    "disgust": {"emoji":"🤢","color":( 35,142, 107),"comment":"불편해 보여요"},
    "fear":    {"emoji":"😨","color":(128,  0, 128),"comment":"긴장된 표정이에요"},
}

# 배경 분위기 × 표정 어울림 점수 테이블
EMOTION_SCORES = {
    "따뜻한색_food":{"happy":100,"surprise":85,"neutral":60,"sad":30,"angry":20,"disgust":20,"fear":20},
    "따뜻한색":     {"happy": 95,"surprise":80,"neutral":65,"sad":35,"angry":25,"disgust":25,"fear":25},
    "감성적인색":   {"neutral":100,"sad":85,"angry":80,"happy":55,"surprise":60,"disgust":70,"fear":65},
    "cozy":         {"happy": 95,"surprise":75,"neutral":70,"sad":40,"angry":20,"disgust":20,"fear":20},
    "default":      {"happy": 85,"surprise":75,"neutral":80,"sad":50,"angry":40,"disgust":40,"fear":40},
}

import mediapipe as mp

from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions
from mediapipe.tasks.python.vision import ImageSegmenter, ImageSegmenterOptions


class _FaceMeshCompat:
    class FaceMesh:
        def __init__(self, static_image_mode=False, max_num_faces=1,
                     refine_landmarks=True, min_detection_confidence=0.5,
                     min_tracking_confidence=0.5):
            import urllib.request, os, tempfile
            model_url = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
            self._model_path = os.path.join(tempfile.gettempdir(), "face_landmarker.task")
            if not os.path.exists(self._model_path):
                print("[mediapipe] face_landmarker.task 다운로드 중...")
                urllib.request.urlretrieve(model_url, self._model_path)
            opts = FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=self._model_path),
                running_mode=mp_vision.RunningMode.IMAGE,
                num_faces=max_num_faces,
                min_face_detection_confidence=min_detection_confidence,
                min_face_presence_confidence=min_tracking_confidence,
                output_face_blendshapes=True,   # 표정 인식용 활성화
                output_facial_transformation_matrixes=False,
            )
            self._det = FaceLandmarker.create_from_options(opts)

        def process(self, rgb_frame):
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            result = self._det.detect(mp_img)
            return _FaceResult(result)

        def __enter__(self): return self
        def __exit__(self, *a): pass


class _FaceResult:
    def __init__(self, result):
        if result.face_landmarks:
            self.multi_face_landmarks = [_LandmarkList(lms) for lms in result.face_landmarks]
        else:
            self.multi_face_landmarks = None
        # blendshapes 저장 (detect_emotion_blendshapes에서 사용)
        self.face_blendshapes = result.face_blendshapes if result.face_blendshapes else None


class _LandmarkList:
    def __init__(self, lms):
        self.landmark = lms


class _SelfieSegCompat:
    class SelfieSegmentation:
        def __init__(self, model_selection=1):
            import urllib.request, os, tempfile
            model_url = "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite"
            self._model_path = os.path.join(tempfile.gettempdir(), "selfie_segmenter.tflite")
            if not os.path.exists(self._model_path):
                print("[mediapipe] selfie_segmenter.tflite 다운로드 중...")
                urllib.request.urlretrieve(model_url, self._model_path)
            opts = ImageSegmenterOptions(
                base_options=mp_python.BaseOptions(model_asset_path=self._model_path),
                running_mode=mp_vision.RunningMode.IMAGE,
                output_category_mask=False,
                output_confidence_masks=True,
            )
            self._seg = ImageSegmenter.create_from_options(opts)

        def process(self, rgb_frame):
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            result = self._seg.segment(mp_img)
            mask = result.confidence_masks[0].numpy_view() if result.confidence_masks else None
            return _SegResult(mask)

        def __enter__(self): return self
        def __exit__(self, *a): pass


class _SegResult:
    def __init__(self, mask):
        self.segmentation_mask = mask


mp_face_mesh  = _FaceMeshCompat
mp_selfie_seg = _SelfieSegCompat

# ── 폰트 캐시 ────────────────────────────────────────────────────────────
_font_cache: dict = {}

def _font(size: int):
    if size not in _font_cache:
        try:    _font_cache[size] = ImageFont.truetype(FONT_PATH, size)
        except: _font_cache[size] = ImageFont.load_default()
    return _font_cache[size]

def _text_sz(text: str, size: int):
    d = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    b = d.textbbox((0, 0), text, font=_font(size))
    return b[2] - b[0], b[3] - b[1]

def _put(draw, text: str, xy, size: int, bgr, bg=None, pad: int = 5):
    f = _font(size)
    x, y = xy
    bbox = draw.textbbox((x, y), text, font=f)
    if bg is not None:
        draw.rectangle([bbox[0]-pad, bbox[1]-pad, bbox[2]+pad, bbox[3]+pad],
                       fill=(bg[2], bg[1], bg[0]))
    draw.text((x, y), text, font=f, fill=(bgr[2], bgr[1], bgr[0]))

# ── 저장 리포트 파일 생성 ───────────────────────────────────────────────
def save_capture_report(txt_path, timestamp, score, mode, emotion_name,
                        place, light_label, emotion_score_val, gemini_text):
    emotion_label = "알 수 없음"
    if emotion_name:
        emo_name = EMOTION_KR.get(emotion_name, emotion_name)
        emo_emoji = EMOTION_INFO.get(emotion_name, {}).get("emoji", "")
        emotion_label = f"{emo_name} {emo_emoji}".strip()

    lines = [
        f"촬영 시각: {timestamp}",
        f"구도 점수: {score}점",
        f"촬영 모드: {mode}",
        f"표정: {emotion_label}",
        f"장소 추정: {place if place else '알 수 없음'}",
        f"조명: {light_label}",
        f"표정 어울림 점수: {emotion_score_val}점",
        f"Gemini 추천: {gemini_text if gemini_text else '없음'}",
    ]
    try:
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
    except Exception as e:
        print(f"[리포트 저장 오류] {e}")


def compose_capture(frame_raw, info_dict):
    """원본 프레임 하단에 촬영 정보를 합성하여 저장용 이미지를 반환."""
    img = Image.fromarray(cv2.cvtColor(frame_raw, cv2.COLOR_BGR2RGB)).convert("RGBA")
    w, h = img.size
    font = _font(16)
    line_height = 22
    padding = 12

    lines = []
    first_line = f"📅 {info_dict.get('촬영시각', '')}"
    if info_dict.get('장소'):
        first_line += f"        📍 {info_dict['장소']}"
    lines.append(first_line)
    lines.append(f"🎯 총점: {info_dict.get('총점', 0)}점  구도: {info_dict.get('구도점수', 0)}점")
    lines.append(f"{info_dict.get('표정명', '')} ({info_dict.get('표정점수', 0)}점)       💡 조명: {info_dict.get('조명', '')}")
    lines.append(f"📷 모드: {info_dict.get('모드', '')}")

    gemini_text = info_dict.get('gemini추천', '')
    if gemini_text:
        chunks = [gemini_text[i:i+35] for i in range(0, len(gemini_text), 35)]
        lines.append("🤖 AI: " + chunks[0])
        lines.extend([f"   {c}" for c in chunks[1:]])

    panel_h = padding * 2 + len(lines) * line_height
    panel_w = int(w * 0.55)
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw_overlay = ImageDraw.Draw(overlay)
    draw_overlay.rectangle([0, h - panel_h, panel_w, h], fill=(0, 0, 0, 180))
    img = Image.alpha_composite(img, overlay)

    draw = ImageDraw.Draw(img)
    y = h - panel_h + padding
    for line in lines:
        draw.text((padding, y), line, font=font, fill=(255, 255, 255))
        y += line_height

    return cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2BGR)

# ── 구도 점수 실시간 그래프 ─────────────────────────────────────────────
def draw_score_trend(frame, score_history, x, y, width, height):
    if width < 30 or height < 30:
        return

    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x + width, y + height), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
    cv2.rectangle(frame, (x, y), (x + width, y + height), (180, 180, 180), 1, cv2.LINE_AA)

    inner_x = x + 6
    inner_y = y + 20
    inner_w = width - 12
    inner_h = height - inner_y + y - 6
    if inner_w <= 4 or inner_h <= 4:
        return

    if score_history:
        pts = []
        for idx, score in enumerate(score_history):
            px = inner_x + int((idx / max(len(score_history) - 1, 1)) * inner_w)
            py = inner_y + int((1.0 - min(max(score, 0), 100) / 100.0) * inner_h)
            pts.append((px, py))
        for i in range(1, len(pts)):
            prev = pts[i - 1]
            cur  = pts[i]
            v    = score_history[i]
            if v >= 90:
                col = (0, 220, 60)
            elif v < 60:
                col = (80, 80, 255)
            else:
                col = (0, 200, 255)
            cv2.line(frame, prev, cur, col, 2, cv2.LINE_AA)

    # 상단 레이블은 PIL로 그릴 예정
    return

# ── 비동기 태스크 (YOLO·FER 스레드 분리) ─────────────────────────────────
class AsyncTask:
    """백그라운드 스레드에서 함수를 실행하고 최신 결과를 캐싱."""
    def __init__(self):
        self.result = None
        self._lock  = threading.Lock()
        self._busy  = False

    def run(self, fn, *args):
        if self._busy:
            return
        self._busy = True
        threading.Thread(target=self._worker, args=(fn,) + args, daemon=True).start()

    def _worker(self, fn, *args):
        try:    r = fn(*args)
        except: r = None
        with self._lock:
            self.result = r
        self._busy = False

    def get(self):
        with self._lock:
            return self.result

# ── 조명 분석 ────────────────────────────────────────────────────────────
def analyze_lighting(frame):
    h, w = frame.shape[:2]
    b = 60
    segs = [frame[:b, :], frame[h-b:, :], frame[:, :b], frame[:, w-b:]]
    bg   = np.concatenate([s.reshape(-1, 3) for s in segs]).astype(np.float32)
    bm, gm, rm = np.mean(bg[:, 0]), np.mean(bg[:, 1]), np.mean(bg[:, 2])
    hsv = cv2.cvtColor(bg.reshape(-1, 1, 3).astype(np.uint8),
                       cv2.COLOR_BGR2HSV).reshape(-1, 3)
    sm = float(np.mean(hsv[:, 1]))
    if rm > bm + 25 and rm > gm + 15 and sm > 55:
        return "감성적인색", (30, 30, 210)
    if rm > bm + 15 and gm > bm + 5  and sm > 35:
        return "따뜻한색",   (0, 120, 255)
    return "밝은색", (210, 210, 210)

# ── 역광 감지 ────────────────────────────────────────────────────────────
def detect_backlight(frame, face_lm, w, h):
    if face_lm is None:
        return False

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    xs = [lm.x * w for lm in face_lm]
    ys = [lm.y * h for lm in face_lm]

    fx1, fy1 = max(0, int(min(xs))), max(0, int(min(ys)))
    fx2, fy2 = min(w, int(max(xs))), min(h, int(max(ys)))

    if fx2 <= fx1 or fy2 <= fy1:
        return False

    face_b = float(np.mean(gray[fy1:fy2, fx1:fx2]))

    if face_b > 90:
        return False

    bd = 55
    bg_b = float(np.mean([
        np.mean(gray[:bd, :]),
        np.mean(gray[h-bd:, :]),
        np.mean(gray[:, :bd]),
        np.mean(gray[:, w-bd:])
    ]))

    _, bright = cv2.threshold(gray, 235, 255, cv2.THRESH_BINARY)
    fm = np.zeros_like(gray)
    p = 20
    fm[max(0, fy1-p):min(h, fy2+p), max(0, fx1-p):min(w, fx2+p)] = 255

    direct = (
        np.sum(cv2.bitwise_and(bright, cv2.bitwise_not(fm)) > 0)
        / (h * w)
    ) > 0.08

    return (bg_b - face_b) > BACKLIGHT_THRESH and direct

# ── 얼굴 그늘 감지 ───────────────────────────────────────────────────────
def detect_face_shadow(frame, face_lm, w, h):
    """
    얼굴 ROI 밝기를 분석해 그늘 심도와 좌우 조명 불균형을 반환.
    shadow_ratio > 0.45 이고 face_mean < 100 이면 그늘 심함으로 판정.
    Returns (is_shadowed: bool, shadow_ratio: float, imbalance_msg: str|None)
    """
    if face_lm is None:
        return False, 0.0, None

    xs = [lm.x * w for lm in face_lm]
    ys = [lm.y * h for lm in face_lm]
    x1 = max(0, int(min(xs)));  y1 = max(0, int(min(ys)))
    x2 = min(w, int(max(xs)));  y2 = min(h, int(max(ys)))

    if x2 <= x1 or y2 <= y1:
        return False, 0.0, None

    gray      = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    face_mean = float(np.mean(gray))
    shadow_ratio = float(np.sum(gray <= 90) / gray.size)
    imbalance_msg = None

    fh, fw = gray.shape[:2]
    if fw >= 4:
        mid = fw // 2
        left_mean  = float(np.mean(gray[:, :mid]))
        right_mean = float(np.mean(gray[:, mid:]))
        diff = abs(left_mean - right_mean)
        if diff >= 25:
            if right_mean > left_mean:
                imbalance_msg = "💡 오른쪽 조명이 강합니다. 왼쪽으로 이동해보세요."
            else:
                imbalance_msg = "💡 왼쪽 조명이 강합니다. 오른쪽으로 이동해보세요."

    return (shadow_ratio > 0.45 and face_mean < 100), shadow_ratio, imbalance_msg

# ── 삼분할 & 얼굴 방향(리드룸) ───────────────────────────────────────────
def thirds_pts(w, h):
    return [(w//3, h//3), (2*w//3, h//3), (w//3, 2*h//3), (2*w//3, 2*h//3)]

def face_direction(face_lm):
    """코 끝(landmark 4)이 두 눈 중심 너비 얼마나 치우쳤는지로 얼굴 방향 추정."""
    if face_lm is None or len(face_lm) <= 263:
        return 0.0, "frontal"
    le, re, nose = face_lm[33], face_lm[263], face_lm[4]
    eye_mid = (le.x + re.x) / 2
    eye_w   = abs(re.x - le.x)
    if eye_w < 0.01:
        return 0.0, "frontal"
    turn = (nose.x - eye_mid) / eye_w
    if   turn >  LOOK_THRESHOLD: return turn, "right"
    elif turn < -LOOK_THRESHOLD: return turn, "left"
    return turn, "frontal"

def detect_pitch(face_lm):
    """
    얼굴 상하 각도(pitch) 추정
    return:
        "up"    -> 카메라가 아래쪽에 있음 (올려다보는 구도)
        "down"  -> 카메라가 위쪽에 있음
        "front" -> 정면
    """
    if face_lm is None or len(face_lm) <= 152:
        return "front", 0.0

    nose      = face_lm[4]
    chin      = face_lm[152]
    left_eye  = face_lm[33]
    right_eye = face_lm[263]

    eye_y = (left_eye.y + right_eye.y) / 2

    eye_to_nose  = abs(nose.y - eye_y)
    nose_to_chin = abs(chin.y - nose.y)

    if nose_to_chin < 0.001:
        return "front", 0.0

    ratio = eye_to_nose / nose_to_chin

    if ratio < PITCH_THRESHOLD:
        return "up", ratio
    if ratio > 0.50:
        return "down", ratio

    return "front", ratio

def preferred_thirds(face_lm, w, h):
    """리드룸을 고려한 최적 삼분할 교차점 반환."""
    _, direction = face_direction(face_lm)
    if   direction == "right": return [(w//3, h//3), (w//3, 2*h//3)], direction
    elif direction == "left":  return [(2*w//3, h//3), (2*w//3, 2*h//3)], direction
    return thirds_pts(w, h), direction

# ── EAR(Eye Aspect Ratio) 계산 (2단계) ──────────────────────────────────
def calc_ear(face_lm, w, h):
    """
    양 눈 EAR 평균을 반환. EAR_THRESHOLD 미만이면 눈이 감긴 것으로 판단.
    좌안 랜드마크: 코너 33/133, 위 눈꺼풀 159/158, 아래 눈꺼풀 145/153
    우안 랜드마크: 코너 362/263, 위 눈꺼풀 386/385, 아래 눈꺼풀 374/380
    """
    if face_lm is None or len(face_lm) <= 386:
        return 1.0  # 랜드마크 없으면 눈 뜬 것으로 간주

    def _dist(a, b):
        return math.hypot((a.x - b.x) * w, (a.y - b.y) * h)

    def _eye_ear(c1, c2, u1, u2, l1, l2):
        # 수직 거리 2개 / 수평 거리 1개 → EAR
        v1 = _dist(face_lm[u1], face_lm[l1])
        v2 = _dist(face_lm[u2], face_lm[l2])
        hz = _dist(face_lm[c1], face_lm[c2])
        return (v1 + v2) / (2.0 * hz) if hz > 0.001 else 1.0

    left_ear  = _eye_ear(33,  133, 159, 158, 145, 153)   # 좌안
    right_ear = _eye_ear(362, 263, 386, 385, 374, 380)   # 우안
    return (left_ear + right_ear) / 2.0

# ── 리드룸 체크 ──────────────────────────────────────────────────────────
def check_leadroom(face_lm, look_dir, w):
    if face_lm is None:
        return False
    cx = int(np.mean([lm.x * w for lm in face_lm]))
    if look_dir == "left":
        return cx >= int(w * 0.60)
    if look_dir == "right":
        return cx <= int(w * 0.60)
    return int(w * 0.25) <= cx <= int(w * 0.75)

# ── 얼굴 크기 비율 체크 ──────────────────────────────────────────────────
def check_face_ratio(face_lm, w, h, objects):
    if face_lm is None:
        return False, None, 0.0

    xs = [lm.x * w for lm in face_lm]
    ys = [lm.y * h for lm in face_lm]
    x1 = max(0, int(min(xs)))
    y1 = max(0, int(min(ys)))
    x2 = min(w, int(max(xs)))
    y2 = min(h, int(max(ys)))
    face_area = max(0, x2 - x1) * max(0, y2 - y1)
    face_ratio = float(face_area) / float(max(1, w * h))

    obj_count = sum(1 for o in objects if o[0] != "person")
    ratio_msg = None
    if obj_count >= 3:
        if face_ratio > 0.55:
            ratio_msg = "📏 배경이 안 보여요. 뒤로 물러나보세요"
        ideal_min, ideal_max = 0.02, 0.55
    else:
        if face_ratio > 0.65:
            ratio_msg = "📏 조금 뒤로 물러나보세요"
        ideal_min, ideal_max = 0.08, 0.65

    if ideal_min <= face_ratio <= ideal_max:
        score_face_ratio = 20
    elif face_ratio > ideal_max:
        score_face_ratio = max(0, int(20 * (1.0 - min((face_ratio - ideal_max) / ideal_max, 1.0))))
    else:
        score_face_ratio = max(0, int(20 * (face_ratio / ideal_min)))

    is_ok = ratio_msg is None
    return is_ok, ratio_msg, face_ratio, score_face_ratio

# ── 인물 실루엣 ──────────────────────────────────────────────────────────
def get_silhouettes(mask, persons, w, h):
    if mask is None:
        return []
    bm = (mask > 0.5).astype(np.uint8) * 255
    if not persons:
        cs, _ = cv2.findContours(bm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cs:
            c = max(cs, key=cv2.contourArea)
            if cv2.contourArea(c) > 500:
                return [(c, True)]
        return []
    sorted_p = sorted(persons, key=lambda b: (b[2]-b[0])*(b[3]-b[1]), reverse=True)
    max_a    = (sorted_p[0][2]-sorted_p[0][0]) * (sorted_p[0][3]-sorted_p[0][1])
    result   = []
    for b in sorted_p:
        area    = (b[2]-b[0]) * (b[3]-b[1])
        is_main = area >= max_a * MAIN_RATIO and area >= MIN_PERSON_AREA
        x1, y1  = max(0, int(b[0])), max(0, int(b[1]))
        x2, y2  = min(w, int(b[2])), min(h, int(b[3]))
        reg = np.zeros((h, w), np.uint8)
        reg[y1:y2, x1:x2] = 255
        pm  = cv2.bitwise_and(bm, reg)
        cs, _ = cv2.findContours(pm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cs:
            c = max(cs, key=cv2.contourArea)
            if cv2.contourArea(c) > 300:
                result.append((c, is_main))
    return result

# ── 표정 추천 ────────────────────────────────────────────────────────────
def recommend_expression(light_label, objects):
    obj_set  = {o[0] for o in objects}
    has_food = bool(obj_set & FOOD_ITEMS)
    has_cozy = bool(obj_set & COZY_ITEMS)
    if light_label == "따뜻한색":
        if has_food:
            return "happy", "☀ 음식·음료 + 따뜻한 조명 → 부드러운 미소를 지어보세요!"
        return "happy", "따뜻한 조명이 감돕니다. 밝은 미소가 잘 어울려요!"
    if light_label == "감성적인색":
        return "neutral", "시크한 분위기. 무표정이나 강렬한 눈빛을 연출해 보세요."
    if has_cozy:
        return "happy", "밝고 아늑한 공간! 편한 미소로 사진을 완성하세요."
    return "neutral", "자연스러운 표정이 가장 잘 어울립니다."

def calc_emotion_scores_all(light_label, objects):
    """현재 배경 분위기와 객체에 기반한 모든 표정의 100점 만점 점수 딕셔너리."""
    obj_set  = {o[0] for o in objects}
    has_food = bool(obj_set & FOOD_ITEMS)
    has_cozy = bool(obj_set & COZY_ITEMS)

    if light_label == "따뜻한색" and has_food:
        return {
            "happy":100, "surprise":85, "neutral":60,
            "sad":30, "angry":20, "disgust":10, "fear":25,
        }
    if light_label == "따뜻한색":
        return {
            "happy":95, "surprise":80, "neutral":65,
            "sad":35, "angry":25, "disgust":15, "fear":25,
        }
    if light_label == "감성적인색":
        return {
            "happy":55, "surprise":60, "neutral":100,
            "sad":85, "angry":80, "disgust":40, "fear":60,
        }
    if has_cozy:
        return {
            "happy":95, "surprise":75, "neutral":70,
            "sad":40, "angry":20, "disgust":15, "fear":25,
        }
    return {
        "happy":85, "surprise":75, "neutral":80,
        "sad":50, "angry":40, "disgust":30, "fear":35,
    }


def emotion_score(light_label, objects, emotion_name):
    """감지된 표정 하나에 대한 100점 만점 점수 반환."""
    if not emotion_name:
        return 0
    table = calc_emotion_scores_all(light_label, objects)
    return table.get(emotion_name, 50)


def calc_total_score(score_composition, emotion_score_val, light_label, backlit):
    """구도·표정·조명을 각각 100점으로 환산한 뒤 평균 총점을 반환."""
    if backlit:
        score_light = 0
    elif light_label == "밝은색":
        score_light = 70
    elif light_label == "따뜻한색":
        score_light = 95
    elif light_label == "감성적인색":
        score_light = 90
    else:
        score_light = 70

    total = int((score_composition + emotion_score_val + score_light) / 3)
    return total, score_light


def infer_place(objects):
    """YOLO 감지 사물 조합으로 현재 장소를 추론. 해당 없으면 None 반환."""
    obj_set = {o[0] for o in objects}
    if "dining table" in obj_set and "fork" in obj_set:
        return "식당 🍽️"
    if "cup" in obj_set and "laptop" in obj_set:
        return "카페 ☕"
    if "laptop" in obj_set and "keyboard" in obj_set:
        return "사무실/책상 💻"
    if "couch" in obj_set:
        return "거실 🛋️"
    if "refrigerator" in obj_set or "microwave" in obj_set:
        return "주방 🍳"
    if "bed" in obj_set:
        return "침실 🛏️"
    if "cup" in obj_set:
        return "카페 ☕"
    if "book" in obj_set:
        return "서재 📚"
    if "suitcase" in obj_set:
        return "여행 중 🧳"
    if "bicycle" in obj_set or "bench" in obj_set:
        return "야외/공원 🌳"
    if "car" in obj_set:
        return "도로/주차장 🚗"
    return None

# ── YOLO 워커 ────────────────────────────────────────────────────────────
def run_yolo(yolo, frame):
    res = yolo(frame, verbose=False, conf=YOLO_CONF)[0]

    persons = []
    objects = []

    for box in res.boxes:
        cls  = int(box.cls[0])
        nm   = res.names[cls]
        xy   = box.xyxy[0].cpu().numpy()
        cf   = float(box.conf[0])
        x1, y1, x2, y2 = xy
        w_box = x2 - x1
        h_box = y2 - y1
        ratio = h_box / max(w_box, 1)

        if nm == "person":
            persons.append(xy)
            continue

        if nm == "wine glass":
            if ratio > 1.3:
                nm = "cup"
        elif nm == "bottle" and cf < 0.60:
            nm = "cup"
        elif nm == "toothbrush":
            area = w_box * h_box
            is_straw_shape = (ratio > 4.0 and w_box < 40 and h_box > 80 and area < 3500)
            if is_straw_shape:
                nm = "straw"
        elif nm == "cell phone":
            area = w_box * h_box
            if ratio > 1.4 and area > 1500:
                nm = "cup"

        if nm in DRINK_CLASSES:
            nm = "cup"

        if nm in KOREAN_LABELS:
            objects.append((nm, xy, cf))

    return persons, objects[:5]

# ── blendshapes 기반 표정 분류 (FER 대체) ───────────────────────────────
def detect_emotion_blendshapes(face_blendshapes):
    """
    MediaPipe FaceLandmarker blendshapes로 표정을 분류.
    Returns (emotion_str, score_float)
    score = 해당 표정의 blendshape 평균값 (0.0~1.0)
    """
    if face_blendshapes is None or len(face_blendshapes) == 0:
        return "neutral", 0.5

    # blendshapes[0] = 첫 번째 얼굴의 Category 리스트
    bs = {b.category_name: b.score for b in face_blendshapes[0]}

    happy_sc    = (bs.get("mouthSmileLeft",  0) + bs.get("mouthSmileRight", 0)) / 2
    surprise_sc = (bs.get("eyeWideLeft",     0) + bs.get("eyeWideRight",    0)) / 2
    angry_sc    = (bs.get("browDownLeft",    0) + bs.get("browDownRight",   0)) / 2
    sad_sc      = (bs.get("mouthFrownLeft",  0) + bs.get("mouthFrownRight", 0)) / 2

    if   happy_sc    > 0.40: return "happy",    happy_sc
    elif surprise_sc > 0.40: return "surprise", surprise_sc
    elif angry_sc    > 0.35: return "angry",    angry_sc
    elif sad_sc      > 0.30: return "sad",      sad_sc
    else:
        # neutral: 어떤 표정도 강하지 않을수록 높은 점수
        neutral_sc = max(0.1, 1.0 - max(happy_sc, surprise_sc, angry_sc, sad_sc))
        return "neutral", neutral_sc

# ── 프레임 상태 요약 ─────────────────────────────────────────────────────
def summarize_scene(face_lm, light_label, objects, silhouettes,
                    backlit, is_opt, emotion_result, w, h):
    """현재 프레임 분석 결과를 Claude API에 전달할 dict로 반환."""
    pitch_dir       = "front"
    look_dir        = "frontal"
    face_bbox_ratio = 0.0

    if face_lm is not None:
        pitch_dir, _ = detect_pitch(face_lm)
        _, look_dir  = face_direction(face_lm)
        xs = [lm.x * w for lm in face_lm]
        ys = [lm.y * h for lm in face_lm]
        face_bbox_ratio = round(
            ((max(xs) - min(xs)) * (max(ys) - min(ys))) / (w * h), 3
        )

    return {
        "조명":              light_label,
        "역광":              backlit,
        "얼굴_상하각도":     pitch_dir,
        "얼굴_좌우방향":     look_dir,
        "얼굴_감지":         face_lm is not None,
        "현재구도_최적":     is_opt,
        "감지된_사물":       [KOREAN_LABELS.get(o[0], o[0]) for o in objects],
        "표정":              EMOTION_KR.get(emotion_result[0], "")
                             if emotion_result and emotion_result[0] else "",
        "배경인물수":        sum(1 for _, m in silhouettes if not m),
        "화면비율_얼굴크기": face_bbox_ratio,
    }


# ── Gemini API 추천 호출 ─────────────────────────────────────────────────
def ask_gemini_recommendation(scene_dict):
    """
    scene_dict를 gemini-2.0-flash에 보내 촬영 조언을 2~3문장으로 받아 반환.
    전역 _gemini_client 재사용 — 매 호출마다 새로 생성하지 않음.
    실패 / API 키 없음 시 None 반환.
    """
    if _gemini_client is None:
        return None
    try:
        prompt = (
            "너는 사진 촬영 전문가야. "
            "아래 현재 웹캠 상황 데이터를 보고 지금 어떻게 찍으면 가장 잘 나오는지 "
            "한국어로 2~3문장으로 구체적으로 조언해줘. "
            "각도, 표정, 거리, 조명 활용법 중 가장 중요한 것 위주로 말해줘. "
            "절대 규칙처럼 말하지 말고 자연스럽게 제안하듯 말해줘.\n\n"
            f"현재 상황: {json.dumps(scene_dict, ensure_ascii=False)}"
        )
        response = _gemini_client.models.generate_content(
            model   = "gemini-2.0-flash",
            contents= prompt,
            config  = types.GenerateContentConfig(max_output_tokens=120, temperature=0.7),
        )
        return response.text.strip()
    except Exception:
        return None


# ── 음식 모드 전용 평가 (얼굴 없을 때 사물 구도로 평가) ─────────────────
def _evaluate_food(objects, w, h, backlit):
    """
    음식 모드에서 얼굴이 없을 때 호출.
    음식/음료 객체의 중심점을 기준으로 삼분할 평가 후 점수 반환.
    """
    if backlit:
        return False, [], ["역광! 빛을 등지지 마세요"], 0, False

    # FOOD_ITEMS + 컵 계열만 필터
    food_objs = [o for o in objects if o[0] in FOOD_ITEMS or o[0] == "cup"]
    if not food_objs:
        return False, [], ["음식이나 음료를 프레임 안에 넣어보세요."], 0, False

    # 가장 큰 음식 객체를 피사체로 선정
    main = max(food_objs, key=lambda o: (o[1][2]-o[1][0]) * (o[1][3]-o[1][1]))
    box  = main[1]
    cx   = int((box[0] + box[2]) / 2)
    cy   = int((box[1] + box[3]) / 2)

    pts  = thirds_pts(w, h)
    nx, ny = min(pts, key=lambda p: math.hypot(cx-p[0], cy-p[1]))
    dist   = math.hypot(cx-nx, cy-ny)
    thr    = THIRDS_THRESHOLD
    on_thirds = dist <= thr

    arrows = []
    coach  = []
    if not on_thirds:
        coach.append("음식을 삼분할 교차점 근처에 놓아보세요.")
        dx, dy = nx - cx, ny - cy
        if abs(dx) > 30: arrows.append("MOVE_RIGHT" if dx > 0 else "MOVE_LEFT")
        if abs(dy) > 30: arrows.append("MOVE_DOWN"  if dy > 0 else "MOVE_UP")

    # 삼분할 점수를 100점 만점으로 환산
    score = max(0, int(100 * (1.0 - min(dist, thr * 2) / (thr * 2))))
    return on_thirds, arrows, coach, score, False

# ── 풍경 모드 평가 ─────────────────────────────────────────────────────
def _evaluate_landscape(frame, w, h):
    """풍경 모드 전용 평가: 수평선과 하늘 비율 기반 점수."""
    results = []
    score = 0

    # 하단 1/3 영역에서 수평선 감지
    horizon_region = frame[(h * 2) // 3 :, :]
    gray = cv2.cvtColor(horizon_region, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, math.pi / 180, threshold=60, minLineLength=80, maxLineGap=15)

    horiz_ok = False
    if lines is not None:
        angles = []
        for x1, y1, x2, y2 in lines.reshape(-1, 4):
            angle = abs(math.degrees(math.atan2(float(y2 - y1), float(x2 - x1))))
            if angle > 90:
                angle = 180 - angle
            angles.append(angle)
        if angles:
            horiz_ok = min(angles) <= 5.0

    if not horiz_ok:
        results.append("📐 수평이 기울었어요. 카메라를 수평으로 맞춰보세요.")
    else:
        score += 50

    # 상단 40% 영역에서 하늘 비율 계산
    top_region = frame[: int(h * 0.4), :]
    top_gray = cv2.cvtColor(top_region, cv2.COLOR_BGR2GRAY)
    sky_pixels = np.sum(top_gray >= 150)
    total_pixels = top_gray.size
    sky_ratio = float(sky_pixels) / float(max(1, total_pixels))
    sky_ok = sky_ratio >= 0.20 and float(np.mean(top_gray)) >= 150.0

    if sky_ratio < 0.20:
        results.append("🌅 하늘이 너무 적어요. 카메라를 조금 위로 들어보세요.")
    elif float(np.mean(top_gray)) < 150.0:
        results.append("🌅 하늘이 약간 어두워요. 더 밝은 하늘이 보이도록 각도를 조정해보세요.")
    else:
        score += 50

    results.append("🏞️ 지평선을 삼분할 선에 맞춰보세요.")
    return horizon_ok and sky_ok, [], results, score, False, False

# ── 구도 평가 (1단계: 점수 / 2단계: 눈 깜빡임) ──────────────────────────
def evaluate(face_lm, face_center, w, h, backlit, objects, silhouettes, mode, frame):
    """
    Returns (is_optimal, arrow_actions, coach_msgs, score, eye_closed, is_shadowed)
    arrow_actions : ["MOVE_LEFT", "MOVE_RIGHT", "MOVE_UP", "MOVE_DOWN"]
    coach_msgs    : 한국어 코치 텍스트 리스트
    score         : 0~100 구도 점수 (삼분할 40 + 리드룸 25 + 얼굴비율 20 + 기울기 15)
    eye_closed    : True이면 현재 눈이 감긴 상태 (3단계 자동 캡처 조건에 사용)
    is_shadowed   : True이면 얼굴 그늘 심함
    """
    if mode == "풍경":
        return _evaluate_landscape(frame, w, h)

    # ── 음식 모드 + 얼굴 없음: 사물 구도만으로 평가 ──────────────────────
    if mode == "음식" and face_lm is None:
        is_o, arw, cch, sc, ec = _evaluate_food(objects, w, h, backlit)
        return is_o, arw, cch, sc, ec, False

    # ── 인물·음식 모드 공통 (얼굴 있을 때) ───────────────────────────────
    if face_lm is None:
        return False, [], ["얼굴이 감지되지 않습니다"], 0, False, False
    if backlit:
        return False, [], ["역광! 빛을 등지지 마세요"], 0, False, False

    arrows = []
    coach  = []

    cx, cy = face_center
    xs = [lm.x * w for lm in face_lm]
    ys = [lm.y * h for lm in face_lm]

    # 리드룸 체크
    _, look_dir = face_direction(face_lm)
    leadroom_ok = check_leadroom(face_lm, look_dir, w)
    if not leadroom_ok:
        coach.append("👁️ 시선 방향 쪽으로 공간을 만들어보세요")

    # 얼굴 크기 비율 체크
    face_ratio_ok, face_ratio_msg, face_ratio, score_face_ratio = check_face_ratio(
        face_lm, w, h, objects)
    if face_ratio_msg:
        coach.append(face_ratio_msg)

    # 고개 기울기 & pitch 초기값
    pitch_dir   = "front"
    pitch_ratio = 0.0
    ang         = 0.0

    if len(face_lm) > 263:
        pitch_dir, pitch_ratio = detect_pitch(face_lm)

        if pitch_dir == "up":
            coach.append("카메라가 얼굴 아래쪽에 있습니다. 카메라를 조금 위로 올려주세요.")
        elif pitch_dir == "down":
            coach.append("카메라가 너무 위쪽에 있습니다. 카메라를 조금 내려주세요.")

        le, re = face_lm[33], face_lm[263]
        ang = math.degrees(math.atan2((re.y-le.y)*h, (re.x-le.x)*w))
        if ang >  ANGLE_THRESHOLD * 1.7:
            coach.append("고개가 오른쪽으로 기울어져 있습니다. 왼쪽으로 바로 세워주세요.")
        elif ang < -ANGLE_THRESHOLD * 1.7:
            coach.append("고개가 왼쪽으로 기울어져 있습니다. 오른쪽으로 바로 세워주세요.")

    # 엑스트라 인물
    extras = sum(1 for _, is_main in silhouettes if not is_main)
    if extras >= 2:
        coach.append("주인공 뒤에 사람이 너무 많습니다. 각도를 조금 틀어보세요.")

    # 삼분할 + 리드룸
    pref, look_dir = preferred_thirds(face_lm, w, h)
    nx, ny = min(pref, key=lambda p: math.hypot(cx-p[0], cy-p[1]))
    dist   = math.hypot(cx-nx, cy-ny)
    thr    = THIRDS_THRESHOLD + (30 if objects else 0)
    on_thirds = dist <= thr

    if not on_thirds:
        dx, dy = nx - cx, ny - cy
        if look_dir == "right":
            coach.append("시선이 향하는 쪽에 여백이 부족합니다. 카메라를 왼쪽으로 이동하세요.")
        elif look_dir == "left":
            coach.append("시선이 향하는 쪽에 여백이 부족합니다. 카메라를 오른쪽으로 이동하세요.")

        candidate_arrows = []
        if abs(dx) > 50:
            candidate_arrows.append(("MOVE_RIGHT" if dx > 0 else "MOVE_LEFT", abs(dx)))
        if abs(dy) > 50:
            candidate_arrows.append(("MOVE_DOWN" if dy > 0 else "MOVE_UP", abs(dy)))

        if look_dir == "right":
            candidate_arrows = [(a, v) for a, v in candidate_arrows if a != "MOVE_LEFT"]
        elif look_dir == "left":
            candidate_arrows = [(a, v) for a, v in candidate_arrows if a != "MOVE_RIGHT"]

        candidate_arrows.sort(key=lambda x: x[1], reverse=True)
        for act, _ in candidate_arrows[:2]:
            arrows.append(act)

    # ── 눈 깜빡임 체크 (2단계) ───────────────────────────────────────────
    ear        = calc_ear(face_lm, w, h)
    eye_closed = ear < EAR_THRESHOLD
    if eye_closed:
        coach.append("👁 눈을 뜨세요!")

    # ── 얼굴 그늘 감지 및 좌우 조명 불균형 체크 ──────────────────────────────
    is_shadowed, _, imbalance_msg = detect_face_shadow(frame, face_lm, w, h)
    if is_shadowed and not backlit:
        coach.append("💡 얼굴에 그늘이 많습니다. 조명 가까이 이동하거나 앞으로 나와보세요.")
    if imbalance_msg:
        coach.append(imbalance_msg)

    pitch_ok    = (pitch_dir == "front")
    minor_issue = len(coach) <= 1

    is_opt = (
        leadroom_ok
        and face_ratio_ok
        and on_thirds
        and pitch_ok
        and minor_issue
        and not eye_closed   # 눈이 감겨 있으면 최적 구도 아님
    )

    # ── 점수 계산 (합계 100점) ────────────────────────────────────────────
    # [삼분할 거리 40점] dist가 0이면 40점, thr 이상이면 0점
    score_thirds = max(0, int(40 * (1.0 - min(dist, thr) / max(thr, 1))))

    # [리드룸 25점] 시선 방향 쪽에 충분한 공간이 있으면 만점
    score_leadroom = 25 if leadroom_ok else 0

    # [얼굴 크기 비율 20점] ideal 범위 내면 만점, 어긋나면 감점

    # [고개 기울기 15점] |ang| 가 낮을수록 만점
    max_ang    = ANGLE_THRESHOLD * 1.7
    score_tilt = max(0, int(15 * (1.0 - min(abs(ang), max_ang) / max(max_ang, 1))))

    # [pitch 각도 20점] front=20, up/down은 비율 기반 감점
    if pitch_dir == "front":
        score_pitch = 20
    else:
        # pitch_ratio가 0에 가까울수록 좋은 점수
        score_pitch = max(0, int(20 * (1.0 - min(abs(pitch_ratio), 0.3) / 0.3)))

    score = score_thirds + score_leadroom + score_face_ratio + score_tilt + score_pitch

    return is_opt, arrows, coach, score, eye_closed, is_shadowed

# ── UI 렌더링 ────────────────────────────────────────────────────────────
def draw_ui(frame, face_lm, face_center, silhouettes, is_opt, arrows, coach_msgs,
            light_label, light_color, backlit, objects,
            emotion_result, rec_emotion, rec_msg,
            score, total_score, score_light, emotion_score_val, emotion_scores,
            flash_msg, mode_notice, capture_progress, mode,
            is_shadowed, place, exposure, claude_advice,
            score_history, golden_grid, w, h):
    cx, cy = w // 2, h // 2

    # ── Phase 1: OpenCV ──────────────────────────────────────────────────
    # 자동 캡처 진행 바 (상단, 녹색 — 3초 동안 채워짐)
    if capture_progress > 0:
        bar_w = int(w * capture_progress)
        cv2.rectangle(frame, (0, 0), (bar_w, 7), (0, 220, 60), -1)

    # 격자 그리기
    if golden_grid:
        x1 = int(w / (1 + GOLDEN_RATIO))
        x2 = int(w * GOLDEN_RATIO / (1 + GOLDEN_RATIO))
        y1 = int(h / (1 + GOLDEN_RATIO))
        y2 = int(h * GOLDEN_RATIO / (1 + GOLDEN_RATIO))
        for x in [x1, x2]:
            cv2.line(frame, (x, 0), (x, h), (65, 65, 65), 1, cv2.LINE_AA)
        for y in [y1, y2]:
            cv2.line(frame, (0, y), (w, y), (65, 65, 65), 1, cv2.LINE_AA)
        for px in [x1, x2]:
            for py in [y1, y2]:
                cv2.circle(frame, (px, py), 6, (90, 90, 90), 2, cv2.LINE_AA)
    else:
        for x in [w//3, 2*w//3]:
            cv2.line(frame, (x, 0), (x, h), (65, 65, 65), 1, cv2.LINE_AA)
        for y in [h//3, 2*h//3]:
            cv2.line(frame, (0, y), (w, y), (65, 65, 65), 1, cv2.LINE_AA)
        for px, py in thirds_pts(w, h):
            cv2.circle(frame, (px, py), 10, (90, 90, 90), 1, cv2.LINE_AA)
            cv2.drawMarker(frame, (px, py), (90, 90, 90), cv2.MARKER_CROSS, 18, 1, cv2.LINE_AA)

    # 구도 추이 미니 그래프
    draw_score_trend(frame, score_history, w - 92, 12, 80, 120)

    # 실루엣 외곽선 (메인=컬러, 엑스트라=무시)
    for c, is_main in silhouettes:
        if is_main:
            col = (0, 210, 0) if is_opt else (0, 0, 210)
            cv2.drawContours(frame, [c], -1, col, 3)

    # 그늘 심함 — 얼굴 바운딩 박스를 주황색으로 표시
    if is_shadowed and face_lm is not None:
        xs = [lm.x * w for lm in face_lm]
        ys = [lm.y * h for lm in face_lm]
        cv2.rectangle(frame,
                      (max(0, int(min(xs))), max(0, int(min(ys)))),
                      (min(w, int(max(xs))), min(h, int(max(ys)))),
                      (0, 140, 255), 2)

    # 최적 구도 인곽 테두리
    if is_opt and not backlit:
        cv2.rectangle(frame, (5, 5), (w-5, h-5), (0, 210, 0), 4)

    # 역광 경고 배경
    if backlit:
        warn = "[ 역광 감지 → 빛을 정면으로 받으세요 ]"
        ww, _ = _text_sz(warn, 22)
        cv2.rectangle(frame, (cx-ww//2-10, 46), (cx+ww//2+10, 74), (0, 0, 150), cv2.FILLED)

    # 이동 화살표 (화면 중앙에서 출발)
    if arrows and not backlit:
        fx, fy = cx, cy
        AL, AC = 80, (0, 50, 255)
        tgt = {
            "MOVE_LEFT":  (fx - AL, fy),
            "MOVE_RIGHT": (fx + AL, fy),
            "MOVE_UP":    (fx, fy - AL),
            "MOVE_DOWN":  (fx, fy + AL),
        }
        for act in arrows:
            if act in tgt:
                cv2.arrowedLine(frame, (fx, fy), tgt[act], AC, 3, tipLength=0.35)

    # 사물 바운딩 박스
    for lbl, box, _ in objects:
        cv2.rectangle(frame,
                      (int(box[0]), int(box[1])), (int(box[2]), int(box[3])),
                      (200, 180, 0), 2)

    # ── 하단 코치 패널 — Claude 추천(맨 위) + 기존 코치 메시지 ──────────
    # Claude AI 추천 줄 생성 (40자 단위 줄바꿈)
    claude_lines = []
    if GEMINI_API_KEY:
        if claude_advice:
            txt     = claude_advice
            chunks  = [txt[i:i+40] for i in range(0, len(txt), 40)]
            claude_lines = ["🤖 AI 추천: " + chunks[0]] + \
                           [f"   {c}" for c in chunks[1:]]
        else:
            claude_lines = ["🤖 AI 분석 중..."]

    # 기존 코치 메시지
    regular_coach = []
    if face_lm is not None and not backlit:
        regular_coach.append(f"💡 {rec_msg}")
    regular_coach += [f"📸 {m}" for m in coach_msgs if m not in ("얼굴이 감지되지 않습니다",)]

    all_panel = claude_lines + regular_coach
    if all_panel:
        ph = len(all_panel) * 28 + 16
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, h - ph), (w, h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    # ── Phase 2: PIL 한국어 텍스트 ───────────────────────────────────────
    img  = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img)
    _put(draw, "구도 추이", (w - 90, 12), 14, (220, 220, 220), bg=(15, 15, 15), pad=4)

    # 좌측상단: 조명 → Gemini 상태 → 장소 → 사물 목록
    _put(draw, f"조명: {light_label}", (12, 12), 24, light_color, bg=(15, 15, 15), pad=6)
    y_s = 12 + _text_sz(f"조명: {light_label}", 24)[1] + 8

    # Gemini API 상태 표시
    gemini_on = _gemini_client is not None
    gem_txt   = "gemini 정상 작동" if gemini_on else "gemini 미작동"
    gem_col   = (60, 200, 60) if gemini_on else (80, 80, 220)
    _put(draw, gem_txt, (12, y_s), 14, gem_col, bg=(15, 15, 15), pad=4)
    y_s += _text_sz(gem_txt, 14)[1] + 6

    # 장소 표시 (인식된 경우에만)
    if place:
        _put(draw, f"📍 {place}", (12, y_s), 16, (80, 210, 200), bg=(15, 15, 15), pad=4)
        y_s += _text_sz(f"📍 {place}", 16)[1] + 8

    y_s += 4
    if objects:
        _put(draw, "인식된 사물:", (12, y_s), 16, (160, 160, 160), bg=(15, 15, 15), pad=4)
        y_s += 24
        for lbl, box, _ in objects:
            kr = KOREAN_LABELS.get(lbl, lbl)
            _put(draw, f"  • {kr}", (12, y_s), 16, (0, 200, 255), bg=(15, 15, 15), pad=3)
            y_s += 22
            _put(draw, kr, (int(box[0]), max(0, int(box[1]) - 20)),
                 13, (200, 180, 0), bg=(20, 20, 20), pad=3)

    # ── 우측상단: 총점 + 구도/표정/조명 세부 점수 ──────────────────────────────
    total_txt = f"총점: {total_score}점"
    tw, th    = _text_sz(total_txt, 32)
    if total_score >= 80:
        total_color = (0, 220, 80)
    elif total_score >= 60:
        total_color = (0, 200, 255)
    else:
        total_color = (80, 80, 255)
    _put(draw, total_txt, (w - tw - 14, 12), 32, total_color, bg=(15, 15, 15), pad=6)

    breakdown_y = 12 + th + 6
    _put(draw, f"구도  {score}점", (w - 180, breakdown_y), 16, (200, 200, 200), bg=(15, 15, 15), pad=4)
    _put(draw, f"표정  {emotion_score_val}점", (w - 180, breakdown_y + 22), 16, (200, 200, 200), bg=(15, 15, 15), pad=4)
    _put(draw, f"조명  {score_light}점", (w - 180, breakdown_y + 44), 16, (200, 200, 200), bg=(15, 15, 15), pad=4)

    emotion_y = breakdown_y + 70
    if emotion_result and emotion_result[0]:
        emo_name, emo_conf = emotion_result
        emo_kr  = EMOTION_KR.get(emo_name, emo_name)
        einfo   = EMOTION_INFO.get(emo_name, {"emoji":"","color":(200,200,200),"comment":""})
        emo_col = einfo["color"]

        # 줄 1: 이모지 + 표정명 + 신뢰도
        emo_txt = f"표정: {einfo['emoji']} {emo_kr}  {int(emo_conf * 100)}%"
        ew, eh  = _text_sz(emo_txt, 18)
        _put(draw, emo_txt, (w - ew - 12, emotion_y), 18, emo_col, bg=(15, 15, 15), pad=4)
        emotion_y += eh + 3

        # 줄 2: 한마디 코멘트
        comment = einfo.get("comment", "")
        if comment:
            cw2, ch2 = _text_sz(comment, 14)
            _put(draw, comment, (w - cw2 - 12, emotion_y), 14, emo_col, bg=(15, 15, 15), pad=3)
            emotion_y += ch2 + 3

        # 줄 3: 배경 × 표정 어울림 점수
        e_sc = emotion_score(light_label, objects, emo_name)
        if e_sc >= 80:
            ok_txt, ok_col = f"✨ 분위기 완벽!  {e_sc}점",      (60, 220,  60)
        elif e_sc >= 60:
            ok_txt, ok_col = f"👍 잘 어울려요  {e_sc}점",       (0, 200, 255)
        else:
            ok_txt, ok_col = f"💡 표정을 바꿔보세요  {e_sc}점", (160, 160, 160)
        ow, oh = _text_sz(ok_txt, 15)
        _put(draw, ok_txt, (w - ow - 12, emotion_y), 15, ok_col, bg=(15, 15, 15), pad=3)
        emotion_y += oh + 6

        # 상위 3개 어울리는 표정 및 점수 막대
        if emotion_scores:
            top3 = sorted(emotion_scores.items(), key=lambda x: x[1], reverse=True)[:3]
            bar_left = w - 160
            bar_width_max = 60
            for name, val in top3:
                kr = EMOTION_KR.get(name, name)
                emoji = EMOTION_INFO.get(name, {}).get("emoji", "")
                line_txt = f"{emoji} {kr} {val}점"
                lw, lh = _text_sz(line_txt, 16)
                _put(draw, line_txt, (bar_left - 120, emotion_y), 16, (220, 220, 220), bg=(15, 15, 15), pad=3)
                bar_w = int((val / 100.0) * bar_width_max)
                y0 = emotion_y + lh - 14
                cv2.rectangle(frame, (bar_left, y0), (bar_left + bar_w, y0 + 10), (0, 200, 255), -1)
                emotion_y += lh + 4

    # 중앙상단: 역광 경고
    if backlit:
        warn = "[ 역광 감지 → 빛을 정면으로 받으세요 ]"
        ww, _ = _text_sz(warn, 22)
        _put(draw, warn, (cx - ww//2, 52), 22, (255, 255, 255))

    # 중앙: 최적 구도 or 얼굴 없음
    if is_opt and not backlit:
        opt = "사물 포함 최적 구도!" if objects else "최적 구도!"
        sz  = 44 if objects else 56
        ow, oh = _text_sz(opt, sz)
        _put(draw, opt, (cx - ow//2, cy - oh//2), sz, (0, 210, 0))
    elif face_lm is None:
        nd = "얼굴이 감지되지 않습니다"
        nw, nh = _text_sz(nd, 24)
        _put(draw, nd, (cx - nw//2, cy - nh//2), 24, (0, 150, 255))

    # 하단: 코치 패널 텍스트 (Claude=흰색/회색, 기존=연황색)
    if all_panel:
        ph      = len(all_panel) * 28 + 16
        py_c    = h - ph + 8
        n_cl    = len(claude_lines)
        for i, line in enumerate(all_panel):
            if i < n_cl:
                # AI 추천 있으면 밝은 흰색, 로딩 중이면 흐린 회색
                col = (240, 240, 240) if claude_advice else (110, 110, 110)
            else:
                col = (230, 220, 190)
            _put(draw, line, (14, py_c), 14, col)
            py_c += 28

    # ── 모드 뱃지 (우측 하단, P키 안내 포함) ────────────────────────────────
    mode_labels = {
        "인물": ("📷 인물 모드", (255, 255, 255)),
        "음식": ("🍽️ 음식 모드", (255, 165,  40)),
        "풍경": ("🏞️ 풍경 모드", (160, 220, 255)),
    }
    m_txt, mc = mode_labels.get(mode, (f"📷 {mode} 모드", (200, 200, 200)))
    mw, mh = _text_sz(m_txt, 16)
    _put(draw, m_txt, (w - mw - 12, h - mh - 10), 16, mc, bg=(20, 20, 20), pad=6)
    hint_txt = "P: 모드전환"
    hw, hh = _text_sz(hint_txt, 14)
    _put(draw, hint_txt, (w - hw - 12, h - mh - 10 + mh + 4), 14, (220, 220, 220), bg=(20, 20, 20), pad=4)

    if mode_notice:
        mnw, mnh = _text_sz(mode_notice, 28)
        _put(draw, mode_notice, (cx - mnw // 2, cy - mnh // 2 - 30), 28, (255, 255, 255), bg=(10, 10, 10), pad=10)

    _put(draw, "ESC: 종료", (10, h - 18), 14, (100, 100, 100))
    _put(draw, "SPACE: 촬영", (110, h - 18), 14, (100, 100, 100))
    _put(draw, f"Y/U: 노출 {int(exposure)}", (220, h - 18), 14, (100, 100, 100))
    _put(draw, "G: 격자전환", (360, h - 18), 14, (100, 100, 100))

    # ── 자동 캡처 플래시 메시지 (3단계) ──────────────────────────────────
    if flash_msg:
        fw, fh = _text_sz(flash_msg, 44)
        _put(draw, flash_msg,
             (cx - fw // 2, cy - fh // 2 - 30),
             44, (0, 230, 90), bg=(0, 50, 10), pad=14)

    # 자동 캡처 대기 중 카운트다운 텍스트
    if capture_progress > 0 and not flash_msg:
        remain = AUTO_CAPTURE_HOLD * (1.0 - capture_progress)
        cd_txt = f"📷 {remain:.1f}초 유지하세요..."
        cw, _  = _text_sz(cd_txt, 18)
        _put(draw, cd_txt, (cx - cw // 2, 14), 18, (0, 230, 90), bg=(0, 40, 10), pad=6)

    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

# ── 메인 ─────────────────────────────────────────────────────────────────
def main():
    # captures 폴더가 없으면 자동 생성
    os.makedirs(CAPTURE_DIR, exist_ok=True)
    print(f"[초기화] 캡처 저장 경로: {CAPTURE_DIR}")

    print("[초기화] YOLO 모델 로딩 중... (첫 실행 시 자동 다운로드)")
    yolo = YOLO("yolov8n.pt")

    print("[초기화] 표정 인식: MediaPipe blendshapes 사용 (TensorFlow 불필요)")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[오류] 웹캠 연결이 안됩니다.")
        return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS,          30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)

    # 실제 지원 해상도 읽기 (1280×720 미지원 카메라 대응)
    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[초기화] 실제 해상도: {actual_w}×{actual_h}")

    # 노출 초기값 읽기 (-13~0 범위로 클램프)
    try:
        exposure = float(cap.get(cv2.CAP_PROP_EXPOSURE))
        if exposure == 0.0:
            exposure = -6.0   # 읽기 실패 시 기본값
    except:
        exposure = -6.0

    WIN_NAME = "AI 사진 감독  [ESC: 종료]"
    cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN_NAME, actual_w, actual_h)

    yolo_task   = AsyncTask()
    claude_task = AsyncTask()   # Gemini API 비동기 호출용

    with mp_face_mesh.FaceMesh(
            static_image_mode=False, max_num_faces=1, refine_landmarks=True,
            min_detection_confidence=0.5, min_tracking_confidence=0.5) as face_mesh, \
         mp_selfie_seg.SelfieSegmentation(model_selection=1) as seg:

        fn               = 0
        persons          = []
        objects          = []
        emotion_result   = None
        emotion_history  = deque(maxlen=5)   # 표정 스무딩용 히스토리
        capture_start      = None   # 자동 캡처 조건 충족 시작 시각
        flash_until        = 0.0   # 플래시 메시지 종료 시각
        _manual_flash_name = None  # 수동 캡처 파일명 (플래시 텍스트용)
        mode_idx         = 0     # 0=인물 / 1=음식 / 2=풍경
        shoot_mode       = MODES[mode_idx]
        mode_notice      = None
        mode_notice_until= 0.0
        golden_grid      = False
        score_history    = []
        capture_count    = 0
        emotion_counter  = Counter()
        place_counter    = Counter()
        session_start    = time.time()
        claude_advice    = None  # 최신 AI 추천 텍스트
        prev_scene       = None  # 씬 변화 감지용 이전 scene_dict
        last_gemini_fn   = -90   # 강제 호출 간격 추적용 프레임 번호

        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            frame = cv2.flip(frame, 1)
            frame_raw = frame.copy()
            h, w  = frame.shape[:2]
            rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # YOLO: 백그라운드 스레드, 매 YOLO_INTERVAL 프레임
            if fn % YOLO_INTERVAL == 0:
                yolo_task.run(run_yolo, yolo, frame.copy())
            yr = yolo_task.get()
            if yr is not None:
                persons, objects = yr

            fn += 1

            # MediaPipe: 메인 스레드
            face_res = face_mesh.process(rgb)
            face_lm  = (face_res.multi_face_landmarks[0].landmark
                        if face_res.multi_face_landmarks else None)
            seg_mask = seg.process(rgb).segmentation_mask

            if face_lm:
                xs = [lm.x * w for lm in face_lm]
                ys = [lm.y * h for lm in face_lm]
                face_center = (int(np.mean(xs)), int(np.mean(ys)))
            else:
                face_center = None

            # 표정 인식: blendshapes에서 매 프레임 직접 추출 (스레드 불필요)
            er = detect_emotion_blendshapes(face_res.face_blendshapes)
            emotion_history.append(er)

            # 최근 5프레임 스무딩 — 가장 많이 나온 표정과 그 평균 점수 사용
            if emotion_history:
                best_emotion, _ = Counter(emotion_history).most_common(1)[0][0]
                same_emotions = [score for name, score in emotion_history if name == best_emotion]
                avg_score = sum(same_emotions) / max(1, len(same_emotions))
                emotion_result = (best_emotion, avg_score)

            light_label, light_color = analyze_lighting(frame)
            backlit     = detect_backlight(frame, face_lm, w, h)
            silhouettes = get_silhouettes(seg_mask, persons, w, h)
            rec_emo, rec_msg = recommend_expression(light_label, objects)

            emotion_scores = calc_emotion_scores_all(light_label, objects)
            emotion_score_val = emotion_score(light_label, objects,
                                             emotion_result[0] if emotion_result else None)

            mode = shoot_mode

            # evaluate() — score / eye_closed / is_shadowed 반환
            is_opt, arrows, coach, score, eye_closed, is_shadowed = evaluate(
                face_lm, face_center, w, h, backlit, objects, silhouettes, mode, frame)

            place = infer_place(objects)   # 장소 추론
            total_score, score_light = calc_total_score(score, emotion_score_val,
                                                       light_label, backlit)
            score_history.append(score)
            if emotion_result and emotion_result[0]:
                emotion_counter[emotion_result[0]] += 1
            if place:
                place_counter[place] += 1

            # ── Claude API 추천 (scene_dict 변화 또는 90프레임마다 강제 호출) ──
            if GEMINI_API_KEY:
                scene = summarize_scene(face_lm, light_label, objects,
                                         silhouettes, backlit, is_opt,
                                         emotion_result, w, h)
                current_scene = {
                    "조명": scene["조명"],
                    "얼굴_상하각도": scene["얼굴_상하각도"],
                    "얼굴_좌우방향": scene["얼굴_좌우방향"],
                    "감지된_사물": scene["감지된_사물"],
                }

                if (prev_scene is None or
                        current_scene != prev_scene or
                        fn - last_gemini_fn >= 90):
                    claude_task.run(ask_gemini_recommendation, scene)
                    prev_scene = current_scene
                    last_gemini_fn = fn

                cr = claude_task.get()
                if cr is not None:
                    claude_advice = cr

            # ── 자동 캡처 로직 (3단계) ──────────────────────────────────
            now = time.time()
            capture_ok = (
                total_score >= AUTO_CAPTURE_SCORE
                and not eye_closed
                and face_lm is not None
                and not backlit
            )

            if capture_ok:
                if capture_start is None:
                    capture_start = now
                elapsed          = now - capture_start
                capture_progress = min(elapsed / AUTO_CAPTURE_HOLD, 1.0)

                if elapsed >= AUTO_CAPTURE_HOLD:
                    # UI 없는 원본 프레임에 정보 패널을 합성하여 저장
                    ts    = time.strftime("%Y%m%d_%H%M%S")
                    fpath = os.path.join(CAPTURE_DIR, f"capture_{ts}.png")
                    emotion_name = emotion_result[0] if emotion_result else None
                    emotion_score_val = emotion_score(light_label, objects, emotion_name) if emotion_name else 0
                    emotion_label = (f"{EMOTION_INFO.get(emotion_name, {}).get('emoji','')} "
                                     f"{EMOTION_KR.get(emotion_name, emotion_name)}").strip() if emotion_name else "무표정"
                    info = {
                        "촬영시각": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "총점": total_score,
                        "구도점수": score,
                        "모드": mode,
                        "표정명": emotion_label,
                        "표정점수": emotion_score_val,
                        "장소": place if place else "",
                        "조명": light_label,
                        "gemini추천": claude_advice or "",
                    }
                    final_img = compose_capture(frame_raw, info)
                    cv2.imwrite(fpath, final_img)
                    capture_count += 1
                    print(f"[캡처] 저장: {fpath}")
                    flash_until   = now + FLASH_DURATION
                    capture_start = None  # 리셋 후 재카운트 방지
            else:
                capture_start    = None
                capture_progress = 0.0

            # 수동 캡처는 파일명 포함, 자동 캡처는 기본 메시지
            if now < flash_until:
                if _manual_flash_name:
                    flash_msg = f"📷 저장완료! {_manual_flash_name}"
                else:
                    flash_msg = "📷 자동 저장됨!"
            else:
                flash_msg          = None
                _manual_flash_name = None   # 플래시 종료 시 초기화

            mode_notice_text = mode_notice if now < mode_notice_until else None
            frame = draw_ui(frame, face_lm, face_center, silhouettes,
                            is_opt, arrows, coach,
                            light_label, light_color, backlit, objects,
                            emotion_result, rec_emo, rec_msg,
                            score, total_score, score_light, emotion_score_val, emotion_scores,
                            flash_msg, mode_notice_text, capture_progress, mode,
                            is_shadowed, place, exposure, claude_advice,
                            score_history, golden_grid, w, h)

            cv2.imshow(WIN_NAME, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == 27:   # ESC → 종료
                break
            if key == 32:   # SPACE → 수동 촬영
                try:
                    from datetime import datetime
                    ts    = datetime.now().strftime("%Y%m%d_%H%M%S")
                    fname = f"capture_{ts}.png"
                    fpath = os.path.join(CAPTURE_DIR, fname)
                    emotion_name = emotion_result[0] if emotion_result else None
                    emotion_score_val = emotion_score(light_label, objects, emotion_name) if emotion_name else 0
                    emotion_label = (f"{EMOTION_INFO.get(emotion_name, {}).get('emoji','')} "
                                     f"{EMOTION_KR.get(emotion_name, emotion_name)}").strip() if emotion_name else "무표정"
                    info = {
                        "촬영시각": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "총점": total_score,
                        "구도점수": score,
                        "모드": mode,
                        "표정명": emotion_label,
                        "표정점수": emotion_score_val,
                        "장소": place if place else "",
                        "조명": light_label,
                        "gemini추천": claude_advice or "",
                    }
                    final_img = compose_capture(frame_raw, info)
                    cv2.imwrite(fpath, final_img)
                    report_path = os.path.splitext(fpath)[0] + ".txt"
                    save_capture_report(
                        report_path, info["촬영시각"],
                        total_score, mode, emotion_name, place,
                        light_label, emotion_score_val, claude_advice)
                    capture_count += 1
                    print(f"[수동 캡처] 저장: {fpath}")
                    print(f"[리포트] 저장: {report_path}")
                    flash_until = time.time() + FLASH_DURATION
                    _manual_flash_name = fname   # draw_ui 플래시 텍스트에 파일명 포함
                except Exception as e:
                    print(f"[수동 캡처 오류] {e}")
            if key == ord('p') or key == ord('P'):   # P → 모드 전환
                mode_idx = (mode_idx + 1) % len(MODES)
                shoot_mode = MODES[mode_idx]
                mode_notice = f"📷 {shoot_mode} 모드"
                mode_notice_until = time.time() + FLASH_DURATION
                capture_start = None
                print(f"[모드 전환] {shoot_mode}")
            if key == ord('g') or key == ord('G'):   # G → 격자 토글
                golden_grid = not golden_grid
                print(f"[격자 전환] {'황금비율' if golden_grid else '삼분할'}")
            if key == ord('u') or key == ord('U'):   # U → 노출 증가
                try:
                    exposure = min(0.0, exposure + 1)
                    cap.set(cv2.CAP_PROP_EXPOSURE, exposure)
                except: pass
            if key == ord('y') or key == ord('Y'):   # Y → 노출 감소
                try:
                    exposure = max(-13.0, exposure - 1)
                    cap.set(cv2.CAP_PROP_EXPOSURE, exposure)
                except: pass

    cap.release()
    cv2.destroyAllWindows()

    duration = int(time.time() - session_start)
    minutes = duration // 60
    seconds = duration % 60
    avg_score = int(round(sum(score_history) / len(score_history))) if score_history else 0
    max_score = max(score_history) if score_history else 0

    best_emotion = "없음"
    if emotion_counter:
        top_emotion, _ = emotion_counter.most_common(1)[0]
        best_emotion = f"{EMOTION_KR.get(top_emotion, top_emotion)} {EMOTION_INFO.get(top_emotion, {}).get('emoji', '')}".strip()

    best_place = "없음"
    if place_counter:
        best_place, _ = place_counter.most_common(1)[0]

    print("====== 세션 요약 ======")
    print(f"총 실행 시간: {minutes}분 {seconds}초")
    print(f"총 촬영 횟수: {capture_count}장")
    print(f"평균 구도 점수: {avg_score}점")
    print(f"최고 구도 점수: {max_score}점")
    print(f"가장 많이 감지된 표정: {best_emotion}")
    print(f"가장 많이 추정된 장소: {best_place}")
    print("======================")


if __name__ == "__main__":
    main()
