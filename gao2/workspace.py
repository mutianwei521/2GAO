"""Zoomable work surface. Pointer coordinates are always mapped back to model pixels."""
import tkinter as tk

import cv2
import numpy as np
from PIL import Image, ImageColor, ImageTk
from .editor import S
from . import studio_ui as ui


class Workspace(tk.Canvas):
    def __init__(self, parent, app):
        super().__init__(parent, bg=ui.WORK, bd=0, highlightthickness=0, width=1, height=1, takefocus=1)
        self.app = app
        self.zoom = 1.
        self.pan = np.zeros(2, float)
        self.last = self.drag = None
        self.drawing = False
        self.bbox_xy = (0, 0, S)
        self.bind("<Configure>", self.resize)
        self.bind("<MouseWheel>", lambda e: self.magnify(1.2 if e.delta > 0 else 1/1.2, (e.x, e.y)))
        self.bind("<Button-2>", self.pan_start)
        self.bind("<B2-Motion>", self.pan_move)
        self.bind("<ButtonRelease-2>", self.pan_end)
        self.bind("<Motion>", self.cursor_at)
        self.bind("<Leave>", lambda e: self.delete("cursor"))
        for i in [1, 3]:
            self.bind(f"<Button-{i}>", lambda e, i=i: self.paint(e, i == 3, True))
            self.bind(f"<B{i}-Motion>", lambda e, i=i: self.paint(e, i == 3, False))
            self.bind(f"<ButtonRelease-{i}>", self.release)

    def resize(self, _=None):
        self.delete("grid")
        for x in range(10, self.winfo_width(), 24):
            for y in range(10, self.winfo_height(), 24):
                self.create_line(x, y, x+2, y, width=2, fill="#182639", tags="grid")
        self.tag_lower("grid")
        self.render()

    def fit(self):
        self.zoom = 1.
        self.pan[:] = 0
        self.render()

    def magnify(self, factor, point=None):
        if self.app.normal is None:
            return
        z = float(np.clip(self.zoom * factor, 1, 6))
        center = np.array((self.winfo_width(), self.winfo_height())) / 2
        rel = np.asarray(point) - center if point is not None else np.zeros(2)
        self.pan = rel - (rel-self.pan)*(z / self.zoom)
        self.zoom = z
        self.render()

    def pan_start(self, e):
        self.drag = (e.x, e.y)
        self.configure(cursor="fleur")

    def pan_move(self, e):
        if self.drag:
            self.pan += np.array((e.x, e.y)) - self.drag
            self.drag = (e.x, e.y)
            self.render()

    def pan_end(self, e):
        self.drag = None
        self.render()

    def point(self, e):
        x, y, side = self.bbox_xy
        u, v = e.x-x, e.y-y
        if 0 <= u < side and 0 <= v < side:
            return u*S//side, v*S//side

    def cursor_at(self, e):
        self.delete("cursor")
        a = self.app
        if a.normal is None or self.point(e) is None:
            return
        px, py = self.point(e)
        a.xy.configure(text=f"X {px:03d}   Y {py:03d}")
        if a.view != "edit" or a.tool == "shape" or a.busy:
            return
        r = a.radius * self.bbox_xy[2] / S
        for color, width in [("#0A1525", 3), (a.active.color if a.tool == "draw" else "#FFFFFF", 1)]:
            self.create_oval(e.x-r, e.y-r, e.x+r, e.y+r, outline=color, width=width, tags="cursor")

    def paint(self, e, right, start):
        a = self.app
        if a.normal is None or a.busy or a.view != "edit":
            return
        pt = self.point(e)
        if start:
            self.focus_set()
            self.last = None
            if pt is None:
                return
            if a.tool == "shape" and a.active.ref is None:
                a.status("need_ref")
                return
            self.drawing = True
            self.before = a.active.snapshot()
            self.changed = False
        if not self.drawing:
            return
        if pt is None:
            self.last = None
            return
        a.active.stroke(pt, a.radius, self.last, right or a.tool == "erase")
        self.last = pt
        if not self.changed:
            _, old_center, old_bits = self.before
            if old_center == a.active.center and np.array_equal(old_bits, np.packbits(a.active.region)):
                return
            self.changed = True
            a.active.checkpoint(self.before)
            a.invalidate()
            a.controls()
        self.render()
        self.cursor_at(e)

    def release(self, e):
        if self.drawing:
            self.drawing = False
            self.last = None
            self.app.edit_status()
            self.app.refresh()

    def _empty(self, w, h):
        # An exploded view of the base, placement mask and finished surface.
        a = self.app
        cx, cy = w//2, h//2 - 74
        for k, (fill, line, grid) in enumerate([("#111F3B", "#436DD6", "#213663"),
                                                ("#113246", "#479AD7", "#174461"),
                                                ("#103A40", ui.ACCENT, "#1B5558")]):
            y = cy + 36 - k*32

            def pt(u, v):
                return cx+round((u-v)*60), y+round((u+v-2)*29)

            outline = [pt(0, 0), pt(2, 0), pt(2, 2), pt(0, 2)]
            self.create_polygon(outline, fill=fill, tags="scene")
            for j in range(1, 10):
                t = j/5
                self.create_line(*pt(t, 0), *pt(t, 2), fill=grid, tags="scene")
                self.create_line(*pt(0, t), *pt(2, t), fill=grid, tags="scene")
            self.create_polygon(outline, outline=line, width=2, fill="", tags="scene")
            for x, yy in [pt(0, 2), pt(2, 0), pt(2, 2)]:
                self.create_oval(x-3, yy-3, x+3, yy+3, fill=line, outline="", tags="scene")
        for sign in [-1, 1]:
            x = cx + sign*120
            self.create_line(x, cy-65, x, cy+60, fill="#33677F", dash=(2, 4), tags="scene")
        pts = [(-48, 8), (-24, 3), (-16, -5), (9, -3), (19, -11), (46, -12)]
        self.create_line(*[(cx+x, cy-28+y) for x, y in pts], width=4, fill="#A0FFF1",
                         joinstyle="round", capstyle="round", tags="scene")
        self.create_line(cx-16, cy-33, cx-10, cy-43, cx+1, cy-48, width=2, fill=ui.ACCENT, tags="scene")
        self.create_text(cx, cy+131, text=a.t("empty_title"), font=ui.font(23, True), fill=ui.INK, tags="scene")
        self.create_text(cx, cy+168, text=a.t("empty_note"), font=ui.font(13), fill=ui.SOFT,
                         width=w-34, justify="center", tags="scene")
        self.create_window(cx, cy+220, window=a.welcome, tags="scene")

    def render(self):
        a = self.app
        w, h = self.winfo_width(), self.winfo_height()
        if min(w, h) < 30:
            return
        self.delete("scene", "cursor")
        self.configure(cursor="crosshair" if a.view == "edit" and a.normal is not None and not a.busy else "arrow")
        if a.normal is None:
            self._empty(w, h)
            return
        side = int((min(w, h)-42) * self.zoom)
        limit = np.maximum(0, (side+42-np.array([w, h]))/2)
        self.pan = np.clip(self.pan, -limit, limit)
        x, y = ((np.array([w, h])-side)/2+self.pan).round().astype(int).tolist()
        self.bbox_xy = (x, y, side)
        a.zoom_label.configure(text=f"{side/S*100:.0f}%")
        marks = []
        if a.view == "result":
            img = a.plan["composite"] if a.comparing else a.result["image"]
        elif a.view == "paste":
            img = a.plan["composite"]
        elif a.view == "mask":
            img = a.plan["paste_mask"].astype(np.uint8)*255
        else:
            img = a.normal.copy()
            if a.obj_mask is not None:
                contours = cv2.findContours(a.obj_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
                cv2.drawContours(img, contours, -1, (100, 179, 217), 1)
            for i, layer in enumerate(a.layers):
                mask = layer.target()
                if not mask.any():
                    continue
                col = ImageColor.getrgb(layer.color)
                p = .62 if layer is a.active else .36
                img[mask] = (1-p)*img[mask] + p*np.array(col)
                contours = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
                cv2.drawContours(img, contours, -1, col, 2 if layer is a.active else 1)
                u, v, dx, dy = cv2.boundingRect(mask.astype(np.uint8))
                marks.append((u+dx/2, v, i+1, layer.color))
        # Resize just the visible rectangle, so high zoom never allocates a full 6x image.
        l, t, r, b = max(0, -x), max(0, -y), min(side, w-x), min(side, h-y)
        box = tuple(v*S/side for v in (l, t, r, b))
        method = Image.Resampling.NEAREST if a.view == "mask" or side > S*2 else Image.Resampling.BICUBIC
        self.photo = ImageTk.PhotoImage(Image.fromarray(img).resize((r-l, b-t), method, box=box))
        self.create_image(x+l, y+t, anchor="nw", image=self.photo, tags="scene")
        for u, v, n, col in marks:
            px = x + int(u*side/S)
            py = max(y+14, y + int(v*side/S)-17)
            self.create_oval(px-11, py-11, px+11, py+11, fill=col, outline=ui.BG, tags="scene")
            self.create_text(px, py, text=str(n), fill=ui.WORK, font=ui.font(12, True, True), tags="scene")
        for i in [0, 1]:
            for j in [0, 1]:
                u, v = x-5+i*(side+10), y-5+j*(side+10)
                self.create_line(u+(1-2*i)*17, v, u, v, u, v+(1-2*j)*17,
                                 width=2, fill=ui.ACCENT, tags="scene")
