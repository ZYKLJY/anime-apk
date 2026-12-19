import os
import io
import time
import random
import threading
import urllib.parse

from kivy.app import App
from kivy.clock import Clock
from kivy.graphics.texture import Texture
from kivy.metrics import dp
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.button import Button
from kivy.uix.label import Label
from kivy.uix.scrollview import ScrollView
from kivy.uix.spinner import Spinner
from kivy.uix.image import Image as KivyImage
from kivy.uix.popup import Popup
from kivy.uix.filechooser import FileChooserListView
from kivy.uix.textinput import TextInput

import numpy as np
import cv2
from PIL import Image, ImageDraw

try:
    import requests
except Exception:
    requests = None

try:
    from android.permissions import request_permissions, Permission
    HAS_ANDROID = True
except Exception:
    HAS_ANDROID = False


IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

QUALITY_PRESETS = {
    "高品质": {
        "COLOR_COUNT": 128, "MIN_AREA": 1.0,
        "FILL_EPSILON": 0.0012, "LINE_EPSILON": 0.0020,
    },
    "中品质": {
        "COLOR_COUNT": 64, "MIN_AREA": 2.0,
        "FILL_EPSILON": 0.0025, "LINE_EPSILON": 0.0040,
    },
    "低品质": {
        "COLOR_COUNT": 28, "MIN_AREA": 5.0,
        "FILL_EPSILON": 0.0050, "LINE_EPSILON": 0.0080,
    },
}


def get_user_dir():
    app = App.get_running_app()
    if app is not None:
        return app.user_data_dir
    return os.path.expanduser("~")


def get_public_dir(sub="AnimeDrawer"):
    candidates = [
        f"/storage/emulated/0/Pictures/{sub}",
        f"/sdcard/Pictures/{sub}",
        f"/storage/emulated/0/Download/{sub}",
    ]
    for d in candidates:
        try:
            os.makedirs(d, exist_ok=True)
            test = os.path.join(d, ".test")
            with open(test, "w") as f:
                f.write("ok")
            os.remove(test)
            return d
        except Exception:
            continue
    fallback = os.path.join(get_user_dir(), sub)
    os.makedirs(fallback, exist_ok=True)
    return fallback


def load_image_bgr(path):
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        return None
    try:
        with Image.open(path) as im:
            rgb = np.array(im.convert("RGB"))
            if rgb.ndim == 3 and rgb.size > 0:
                return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except Exception:
        return None
    return None


def rgb_to_hex(rgb):
    r, g, b = [int(max(0, min(255, v))) for v in rgb]
    return f"#{r:02x}{g:02x}{b:02x}"


def approximate_contour(cnt, eps_ratio, min_eps=0.25):
    peri = cv2.arcLength(cnt, True)
    eps = max(min_eps, peri * eps_ratio)
    return cv2.approxPolyDP(cnt, eps, True)


def extract_line_paths(smooth_bgr, preset, draw_mode, W_proc, H_proc):
    gray = cv2.cvtColor(smooth_bgr, cv2.COLOR_BGR2GRAY)

    ksize = 13 if draw_mode == "两个都要" else 15
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)

    local_mean = cv2.GaussianBlur(gray, (15, 15), 0)
    local_diff = local_mean.astype(np.int16) - gray.astype(np.int16)

    if draw_mode == "两个都要":
        dark_core = (
            ((gray < 100) & (local_diff > 12)) |
            ((gray < 140) & (local_diff > 24) & (blackhat > 20))
        ).astype(np.uint8) * 255
        line_mask = dark_core
    else:
        dark_core = (
            ((gray < 105) & (local_diff > 12)) |
            ((gray < 145) & (local_diff > 24) & (blackhat > 20))
        ).astype(np.uint8) * 255

        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = cv2.magnitude(gx, gy)
        strong_edge = ((mag > 150) & (gray < 175)).astype(np.uint8) * 255
        line_mask = cv2.bitwise_or(dark_core, strong_edge)

    min_area = max(6, int(W_proc * H_proc * 0.000015))
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(line_mask, 8)
    clean = np.zeros_like(line_mask)
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        bw = stats[i, cv2.CC_STAT_WIDTH]
        bh = stats[i, cv2.CC_STAT_HEIGHT]
        if area >= min_area or max(bw, bh) >= 12:
            clean[labels == i] = 255
    line_mask = clean

    line_mask = cv2.morphologyEx(
        line_mask, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    )

    line_cnts, _ = cv2.findContours(
        line_mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
    )
    line_paths = []
    min_peri = 18 if draw_mode == "两个都要" else 14

    for cnt in line_cnts:
        peri = cv2.arcLength(cnt, True)
        if peri < min_peri:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        if max(w, h) < 8:
            continue
        approx = approximate_contour(cnt, preset["LINE_EPSILON"], min_eps=0.3)
        if len(approx) >= 2:
            line_paths.append(approx)

    return line_paths


class AnimeDrawerMobile(BoxLayout):
    def __init__(self, **kwargs):
        super().__init__(orientation="vertical", padding=dp(8), spacing=dp(6), **kwargs)

        ud = get_user_dir()
        self.images_dir = os.path.join(ud, "images")
        os.makedirs(self.images_dir, exist_ok=True)
        self.public_dir = get_public_dir()
        self.net_dir = os.path.join(ud, "net_images")
        os.makedirs(self.net_dir, exist_ok=True)

        self.image_paths = []
        self.selected_path = None

        self.is_drawing = False
        self.cancelled = False
        self.event_draw = None

        self.current_quality = "高品质"
        self.current_mode = "两个都要"
        self.bg_hex = "#1A0710"
        self.line_hex = "#120509"

        self.polygons = []
        self.line_paths = []
        self.poly_idx = 0
        self.line_idx = 0

        self.W_target = self.H_target = 0
        self.W_proc = self.H_proc = 0
        self.W_disp = self.H_disp = 0

        self.disp_pil = None
        self.disp_draw = None
        self.texture = None

        self._build_ui()
        self.refresh_images()

    def _build_ui(self):
        title = Label(
            text="动漫线稿填充绘制器 APK版",
            size_hint=(1, None), height=dp(36),
            font_size=dp(18), bold=True, color=(1, 0.6, 0.8, 1)
        )
        self.add_widget(title)

        ctrl = BoxLayout(size_hint=(1, None), height=dp(44), spacing=dp(6))
        self.mode_spinner = Spinner(
            text="两个都要",
            values=("两个都要", "只要填充", "只要线稿"),
            size_hint=(1, 1),
        )
        self.quality_spinner = Spinner(
            text="高品质",
            values=("高品质", "中品质", "低品质"),
            size_hint=(1, 1),
        )
        ctrl.add_widget(self.mode_spinner)
        ctrl.add_widget(self.quality_spinner)
        self.add_widget(ctrl)

        btn_row = BoxLayout(size_hint=(1, None), height=dp(44), spacing=dp(6))
        btn_pick = Button(text="从手机选图")
        btn_pick.bind(on_release=self.open_filechooser)
        btn_net = Button(text="联网拉图")
        btn_net.bind(on_release=self.open_net_popup)
        btn_refresh = Button(text="刷新")
        btn_refresh.bind(on_release=lambda *_: self.refresh_images())
        btn_row.add_widget(btn_pick)
        btn_row.add_widget(btn_net)
        btn_row.add_widget(btn_refresh)
        self.add_widget(btn_row)

        list_scroll = ScrollView(size_hint=(1, 0.25))
        self.list_box = BoxLayout(
            orientation="vertical", size_hint_y=None, spacing=dp(4)
        )
        self.list_box.bind(minimum_height=self.list_box.setter("height"))
        list_scroll.add_widget(self.list_box)
        self.add_widget(list_scroll)

        self.preview = KivyImage(size_hint=(1, 0.52))
        self.add_widget(self.preview)

        bottom = BoxLayout(size_hint=(1, None), height=dp(48), spacing=dp(6))
        self.btn_draw = Button(text="开始绘制")
        self.btn_draw.bind(on_release=self.start_draw)
        self.btn_save = Button(text="保存到相册", disabled=True)
        self.btn_save.bind(on_release=self.save_result)
        self.btn_share = Button(text="上传分享", disabled=True)
        self.btn_share.bind(on_release=self.upload_result)
        bottom.add_widget(self.btn_draw)
        bottom.add_widget(self.btn_save)
        bottom.add_widget(self.btn_share)
        self.add_widget(bottom)

        self.status = Label(
            text="请选择图片", size_hint=(1, None), height=dp(30),
            font_size=dp(12), color=(0.8, 0.8, 0.8, 1)
        )
        self.add_widget(self.status)

    def scan_dirs(self):
        return [self.images_dir, self.public_dir, self.net_dir]

    def refresh_images(self):
        self.list_box.clear_widgets()
        self.image_paths = []
        seen = set()
        for d in self.scan_dirs():
            if not os.path.isdir(d):
                continue
            try:
                for f in sorted(os.listdir(d)):
                    if f.lower().endswith(IMAGE_EXTS):
                        full = os.path.abspath(os.path.join(d, f))
                        if full not in seen:
                            seen.add(full)
                            self.image_paths.append(full)
            except Exception:
                continue

        for path in self.image_paths:
            b = Button(
                text=os.path.basename(path),
                size_hint_y=None,
                height=dp(38),
            )
            b.bind(on_release=lambda inst, p=path: self.select_image(p))
            self.list_box.add_widget(b)

        if not self.image_paths:
            self.status.text = "没有图片：点“从手机选图”或“联网拉图”"

    def select_image(self, path):
        self.selected_path = path
        self.status.text = f"已选：{os.path.basename(path)}"

    def open_filechooser(self):
        content = BoxLayout(orientation="vertical", spacing=dp(6))
        chooser = FileChooserListView(
            path="/storage/emulated/0",
            filters=["*.png", "*.jpg", "*.jpeg", "*.webp", "*.bmp"],
        )
        content.add_widget(chooser)

        btns = BoxLayout(size_hint=(1, None), height=dp(44), spacing=dp(6))
        popup = Popup(title="选择图片", content=content, size_hint=(0.95, 0.95))

        def do_select(*_):
            if not chooser.selection:
                return
            src = chooser.selection[0]
            try:
                name = os.path.basename(src)
                dst = os.path.join(self.images_dir, name)
                with open(src, "rb") as f1, open(dst, "wb") as f2:
                    f2.write(f1.read())
                popup.dismiss()
                self.refresh_images()
                self.select_image(dst)
            except Exception as e:
                self.status.text = f"复制失败：{e}"

        btn_ok = Button(text="选择")
        btn_ok.bind(on_release=do_select)
        btn_cancel = Button(text="取消")
        btn_cancel.bind(on_release=lambda *_: popup.dismiss())
        btns.add_widget(btn_ok)
        btns.add_widget(btn_cancel)
        content.add_widget(btns)
        popup.open()

    def open_net_popup(self):
        if requests is None:
            self.status.text = "缺少 requests"
            return

        content = BoxLayout(orientation="vertical", padding=dp(8), spacing=dp(6))
        source = Spinner(
            text="nekos.best",
            values=("nekos.best", "Wallhaven", "Pollinations"),
            size_hint=(1, None), height=dp(40),
        )
        prompt = TextInput(
            text="anime girl",
            size_hint=(1, None), height=dp(40),
        )
        count = TextInput(
            text="2",
            input_filter="int",
            size_hint=(1, None), height=dp(40),
        )
        log_label = Label(
            text="", size_hint=(1, 0.5), halign="left", valign="top"
        )

        btns = BoxLayout(size_hint=(1, None), height=dp(44), spacing=dp(6))
        popup = Popup(title="联网拉取 / AI 生图", content=content, size_hint=(0.95, 0.85))

        def run_fetch(*_):
            src = source.text
            pr = prompt.text.strip()
            try:
                cnt = max(1, min(10, int(count.text.strip())))
            except ValueError:
                cnt = 1
            log_label.text = f"开始：{src} / {pr} / {cnt}"

            def worker():
                headers = {"User-Agent": "Mozilla/5.0"}
                downloaded = 0
                logs = []
                try:
                    if "nekos.best" in src:
                        cats = ["waifu", "neko", "husbando", "kitsune"]
                        for i in range(cnt):
                            cat = random.choice(cats)
                            r = requests.get(
                                f"https://nekos.best/api/v2/{cat}?amount=1",
                                headers=headers, timeout=20,
                            )
                            r.raise_for_status()
                            img_url = r.json()["results"][0]["url"]
                            ext = os.path.splitext(
                                urllib.parse.urlparse(img_url).path
                            )[1] or ".png"
                            fname = f"net_{cat}_{int(time.time())}_{i}{ext}"
                            path = os.path.join(self.net_dir, fname)
                            ir = requests.get(img_url, headers=headers, timeout=30)
                            ir.raise_for_status()
                            with open(path, "wb") as f:
                                f.write(ir.content)
                            downloaded += 1
                            logs.append(f"成功：{fname}")
                    elif "Wallhaven" in src:
                        q = urllib.parse.quote(pr or "anime")
                        url = (
                            "https://wallhaven.cc/api/v1/search?"
                            f"q={q}&categories=010&purity=100&sorting=random"
                        )
                        r = requests.get(url, headers=headers, timeout=25)
                        r.raise_for_status()
                        items = r.json().get("data", [])
                        for i, item in enumerate(items[:cnt]):
                            img_url = item["path"]
                            ext = os.path.splitext(
                                urllib.parse.urlparse(img_url).path
                            )[1] or ".jpg"
                            fname = f"wallhaven_{int(time.time())}_{i}{ext}"
                            path = os.path.join(self.net_dir, fname)
                            ir = requests.get(img_url, headers=headers, timeout=40)
                            ir.raise_for_status()
                            with open(path, "wb") as f:
                                f.write(ir.content)
                            downloaded += 1
                            logs.append(f"成功：{fname}")
                    else:
                        p = urllib.parse.quote(pr or "anime girl")
                        for i in range(cnt):
                            seed = random.randint(1, 999999)
                            url = (
                                f"https://image.pollinations.ai/prompt/{p}"
                                f"?width=768&height=768&seed={seed}&nologo=true"
                            )
                            logs.append(f"AI生成：seed={seed}")
                            ir = requests.get(url, headers=headers, timeout=90)
                            ir.raise_for_status()
                            fname = f"ai_{int(time.time())}_{i}.jpg"
                            path = os.path.join(self.net_dir, fname)
                            with open(path, "wb") as f:
                                f.write(ir.content)
                            downloaded += 1
                            logs.append(f"成功：{fname}")
                except Exception as e:
                    logs.append(f"失败：{e}")

                def done(_dt):
                    log_label.text = "\n".join(logs)
                    self.refresh_images()
                    self.status.text = f"联网完成：{downloaded} 张"

                Clock.schedule_once(done, 0)

            threading.Thread(target=worker, daemon=True).start()

        btn_fetch = Button(text="开始")
        btn_fetch.bind(on_release=run_fetch)
        btn_close = Button(text="关闭")
        btn_close.bind(on_release=lambda *_: popup.dismiss())
        btns.add_widget(btn_fetch)
        btns.add_widget(btn_close)

        content.add_widget(Label(text="来源", size_hint=(1, None), height=dp(24)))
        content.add_widget(source)
        content.add_widget(Label(text="关键词/提示词", size_hint=(1, None), height=dp(24)))
        content.add_widget(prompt)
        content.add_widget(Label(text="数量", size_hint=(1, None), height=dp(24)))
        content.add_widget(count)
        content.add_widget(log_label)
        content.add_widget(btns)
        popup.open()

    def start_draw(self, *_):
        if self.is_drawing:
            return
        if not self.selected_path or not os.path.isfile(self.selected_path):
            self.status.text = "请先选择图片"
            return

        self.current_mode = self.mode_spinner.text
        self.current_quality = self.quality_spinner.text
        img = load_image_bgr(self.selected_path)
        if img is None:
            self.status.text = "图片读取失败"
            return

        self.cancelled = False
        self.is_drawing = True
        self.btn_draw.disabled = True
        self.btn_save.disabled = True
        self.btn_share.disabled = True
        self.status.text = "正在分析图像..."

        threading.Thread(
            target=self._prepare_data, args=(img,), daemon=True
        ).start()

    def _prepare_data(self, img):
        try:
            orig_h, orig_w = img.shape[:2]
            scale = min(1.0, 1080 / max(orig_w, orig_h))
            tw = int(round(orig_w * scale))
            th = int(round(orig_h * scale))

            proc_cap = 1200
            proc_scale = min(1.0, proc_cap / max(tw, th))
            W_proc = max(1, int(round(tw * proc_scale)))
            H_proc = max(1, int(round(th * proc_scale)))

            img_proc = cv2.resize(img, (W_proc, H_proc), interpolation=cv2.INTER_AREA)
            smooth = cv2.bilateralFilter(img_proc, d=9, sigmaColor=45, sigmaSpace=45)
            smooth = cv2.bilateralFilter(smooth, d=9, sigmaColor=45, sigmaSpace=45)
            smooth = cv2.medianBlur(smooth, 3)

            preset = QUALITY_PRESETS[self.current_quality]
            draw_mode = self.current_mode

            polygons = []
            line_paths = []

            if draw_mode in ("两个都要", "只要填充"):
                lab = cv2.cvtColor(smooth, cv2.COLOR_BGR2LAB)
                pixels = lab.reshape((-1, 3)).astype(np.float32)
                step = max(1, len(pixels) // 25000)
                sample = pixels[::step]
                k = min(preset["COLOR_COUNT"], len(sample))

                criteria = (
                    cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1.0
                )
                _, _, centers_lab = cv2.kmeans(
                    sample, k, None, criteria, 4, cv2.KMEANS_PP_CENTERS
                )
                centers_lab = centers_lab.astype(np.float32)

                labels = np.empty(len(pixels), dtype=np.int32)
                chunk = 60000
                for i in range(0, len(pixels), chunk):
                    part = pixels[i:i + chunk]
                    dist = np.sum(
                        (part[:, None, :] - centers_lab[None, :, :]) ** 2, axis=2
                    )
                    labels[i:i + chunk] = np.argmin(dist, axis=1)
                label_map = labels.reshape((H_proc, W_proc))

                centers_u8 = (
                    np.clip(centers_lab, 0, 255).astype(np.uint8).reshape(1, k, 3)
                )
                centers_rgb = cv2.cvtColor(
                    centers_u8, cv2.COLOR_LAB2RGB
                ).reshape(k, 3)

                for cid in range(k):
                    mask = (label_map == cid).astype(np.uint8) * 255
                    contours, _ = cv2.findContours(
                        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                    )
                    color_hex = rgb_to_hex(centers_rgb[cid])
                    for cnt in contours:
                        area = abs(cv2.contourArea(cnt))
                        if area < preset["MIN_AREA"]:
                            continue
                        approx = approximate_contour(
                            cnt, preset["FILL_EPSILON"], min_eps=0.25
                        )
                        if len(approx) >= 3:
                            polygons.append((area, color_hex, approx))
                polygons.sort(key=lambda x: x[0], reverse=True)

            if draw_mode in ("两个都要", "只要线稿"):
                line_paths = extract_line_paths(
                    smooth, preset, draw_mode, W_proc, H_proc
                )

            def on_ready(_dt):
                self.W_target, self.H_target = tw, th
                self.W_proc, self.H_proc = W_proc, H_proc

                disp_scale = min(1.0, 900 / max(tw, th))
                self.W_disp = max(200, int(round(tw * disp_scale)))
                self.H_disp = max(200, int(round(th * disp_scale)))

                if draw_mode == "只要线稿":
                    self.bg_hex = "#FAF5F8"
                    self.line_hex = "#1A0A12"
                else:
                    self.bg_hex = "#1A0710"
                    self.line_hex = "#120509"

                self.polygons = polygons
                self.line_paths = line_paths
                self.poly_idx = 0
                self.line_idx = 0

                self.disp_pil = Image.new(
                    "RGB", (self.W_disp, self.H_disp), self.bg_hex
                )
                self.disp_draw = ImageDraw.Draw(self.disp_pil)
                self.texture = None
                self._update_preview_texture()

                self.status.text = (
                    f"开始绘制：色块 {len(polygons)}，线稿 {len(line_paths)}"
                )
                self.event_draw = Clock.schedule_interval(self._draw_step, 0.001)

            Clock.schedule_once(on_ready, 0)
        except Exception as e:
            def on_err(_dt):
                self.is_drawing = False
                self.btn_draw.disabled = False
                self.status.text = f"分析失败：{e}"
            Clock.schedule_once(on_err, 0)

    def _update_preview_texture(self):
        if self.disp_pil is None:
            return
        buf = self.disp_pil.tobytes()
        if self.texture is None or self.texture.size != self.disp_pil.size:
            self.texture = Texture.create(
                size=self.disp_pil.size, colorfmt="rgb"
            )
            self.texture.flip_vertical()
        self.texture.blit_buffer(buf, colorfmt="rgb", bufferfmt="ubyte")
        self.preview.texture = self.texture

    def _draw_step(self, dt):
        if self.cancelled or not self.is_drawing:
            return False

        sx = self.W_disp / self.W_proc
        sy = self.H_disp / self.H_proc

        if self.current_mode in ("两个都要", "只要填充"):
            if self.poly_idx < len(self.polygons):
                end = min(len(self.polygons), self.poly_idx + 120)
                for i in range(self.poly_idx, end):
                    _, color_hex, cnt = self.polygons[i]
                    pts = [
                        (float(p[0][0] * sx), float(p[0][1] * sy))
                        for p in cnt
                    ]
                    if len(pts) >= 3:
                        self.disp_draw.polygon(
                            pts, fill=color_hex, outline=color_hex
                        )
                self.poly_idx = end
                self._update_preview_texture()
                self.status.text = (
                    f"填充色块 {self.poly_idx}/{len(self.polygons)}"
                )
                return True

        if self.current_mode in ("两个都要", "只要线稿"):
            if self.line_idx < len(self.line_paths):
                end = min(len(self.line_paths), self.line_idx + 80)
                for i in range(self.line_idx, end):
                    cnt = self.line_paths[i]
                    pts = [
                        (float(p[0][0] * sx), float(p[0][1] * sy))
                        for p in cnt
                    ]
                    if len(pts) >= 2:
                        self.disp_draw.line(pts, fill=self.line_hex, width=1)
                self.line_idx = end
                self._update_preview_texture()
                self.status.text = (
                    f"线稿描边 {self.line_idx}/{len(self.line_paths)}"
                )
                return True

        self._finish_draw()
        return False

    def _finish_draw(self):
        self.is_drawing = False
        if self.event_draw:
            self.event_draw.cancel()
            self.event_draw = None
        self.btn_draw.disabled = False
        self.btn_save.disabled = False
        self.btn_share.disabled = False
        self.status.text = "绘制完成，可保存或上传分享"

    def _render_full(self):
        img = Image.new("RGB", (self.W_target, self.H_target), self.bg_hex)
        draw = ImageDraw.Draw(img)
        sx = self.W_target / self.W_proc
        sy = self.H_target / self.H_proc

        if self.current_mode in ("两个都要", "只要填充"):
            for _, color_hex, cnt in self.polygons:
                pts = [
                    (float(p[0][0] * sx), float(p[0][1] * sy))
                    for p in cnt
                ]
                if len(pts) >= 3:
                    draw.polygon(pts, fill=color_hex, outline=color_hex)

        if self.current_mode in ("两个都要", "只要线稿"):
            for cnt in self.line_paths:
                pts = [
                    (float(p[0][0] * sx), float(p[0][1] * sy))
                    for p in cnt
                ]
                if len(pts) >= 2:
                    draw.line(pts, fill=self.line_hex, width=1)
        return img

    def save_result(self, *_):
        if self.is_drawing or self.W_target <= 0:
            return
        try:
            img = self._render_full()
            base = os.path.splitext(os.path.basename(self.selected_path))[0]
            mode_tag = self.current_mode.replace(" ", "")
            name = f"{base}_{mode_tag}_{self.current_quality}.png"
            out_path = os.path.join(self.public_dir, name)
            img.save(out_path, "PNG")
            self.status.text = f"已保存：{out_path}"
        except Exception as e:
            self.status.text = f"保存失败：{e}"

    def upload_result(self, *_):
        if self.is_drawing or self.W_target <= 0:
            return
        if requests is None:
            self.status.text = "缺少 requests"
            return
        try:
            img = self._render_full()
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            buf.seek(0)

            def worker():
                try:
                    r = requests.post(
                        "https://catbox.moe/user/api.php",
                        data={"reqtype": "fileupload"},
                        files={"fileToUpload": ("draw.png", buf)},
                        timeout=60,
                    )
                    r.raise_for_status()
                    url = r.text.strip()

                    def show(_dt):
                        content = BoxLayout(
                            orientation="vertical", padding=dp(8), spacing=dp(8)
                        )
                        ti = TextInput(text=url, readonly=True)
                        content.add_widget(ti)
                        popup = Popup(
                            title="分享链接", content=content, size_hint=(0.9, 0.4)
                        )
                        btn = Button(text="关闭", size_hint=(1, None), height=dp(40))
                        btn.bind(on_release=lambda *_: popup.dismiss())
                        content.add_widget(btn)
                        popup.open()
                        self.status.text = "上传成功"

                    Clock.schedule_once(show, 0)
                except Exception as e:
                    def err(_dt):
                        self.status.text = f"上传失败：{e}"
                    Clock.schedule_once(err, 0)

            threading.Thread(target=worker, daemon=True).start()
        except Exception as e:
            self.status.text = f"上传失败：{e}"


class AnimeDrawerApp(App):
    def build(self):
        if HAS_ANDROID:
            perms = []
            for name in (
                "INTERNET",
                "ACCESS_NETWORK_STATE",
                "READ_EXTERNAL_STORAGE",
                "WRITE_EXTERNAL_STORAGE",
                "READ_MEDIA_IMAGES",
                "MANAGE_EXTERNAL_STORAGE",
            ):
                if hasattr(Permission, name):
                    perms.append(getattr(Permission, name))
            try:
                request_permissions(perms)
            except Exception:
                pass
        return AnimeDrawerMobile()


if __name__ == "__main__":
    AnimeDrawerApp().run()
