"""Layout and visual state of the 2GAO editor."""
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk
import cv2
import numpy as np

from . import studio_ui as ui
from .editor import FITS, CONTEXTS, COLORS, S
from .workspace import Workspace

CHOICES = {
    "fit": (FITS, tuple("fit_" + mode for mode in FITS)),
    "context": (CONTEXTS, CONTEXTS),
    "color_match": (COLORS, ("global", "local", "off_color")),
}


class Panels:
    def button(self, parent, key, cmd, glyph=None, **kw):
        text = (lambda: self.t(key)) if key else ""
        w = ui.Button(parent, text, cmd, glyph, **kw)
        self.buttons.append(w)
        return w

    def caption(self, parent, key, color=ui.SOFT, size=13, bold=False, **kw):
        w = ui.label(parent, self.t(key), color, size, bold, **kw)
        self.labels.append((w, key))
        return w

    def heading(self, parent, key, glyph, color=ui.ACCENT):
        head = ui.block(parent)
        head.pack(fill="x", padx=18, pady=(17, 12))
        ui.symbol(head, glyph, color, 20).pack(side="left", padx=(0, 8))
        self.heads.append(head)
        self.caption(head, key, ui.INK, 16, True).pack(side="left")
        badge = ui.label(head, "", color, 12, True)
        badge.pack(side="right")
        return badge

    def build(self):
        root = self.root
        ui.theme(root)
        root.title(self.t("title"))
        root.minsize(1040, 650)
        w, h = min(1450, root.winfo_screenwidth()-40), min(916, root.winfo_screenheight()-92)
        root.geometry(f"{w}x{h}")
        self.buttons, self.labels, self.heads, self.setting_rows = [], [], [], []
        self.compact = None
        self.entries, self.rows, self.sliders, self.boxes = [], [], {}, {}
        top = ui.block(root, ui.PANEL, height=64)
        top.pack(fill="x")
        top.pack_propagate(False)
        ui.symbol(top, "logo", size=39).pack(side="left", padx=(20, 7))
        tk.Label(top, text="2GAO", bg=ui.PANEL, fg=ui.INK, font=("Bahnschrift", -27, "bold")).pack(side="left")
        ui.block(top, ui.LINE, width=1, height=23).pack(side="left", padx=17)
        self.caption(top, "studio", ui.SOFT, 15, True).pack(side="left")
        self.save_btn = self.button(top, "export", self.save, "save", width=142, height=38, bold=True)
        self.save_btn.pack(side="right", padx=(15, 20))
        self.lang_buttons = {}
        for code, name in [("en", "EN"), ("zh", "中文")]:
            b = ui.Button(top, name, lambda lang=code: self.switch_language(lang), kind="flat", width=49, bold=True)
            b.pack(side="right")
            self.lang_buttons[code] = b
        ui.block(top, ui.LINE, width=1, height=20).pack(side="right", padx=14)
        self.button(top, "folder", self.open_folder, "folder", kind="flat", width=132).pack(side="right")
        ui.rule(root)
        bottom = ui.block(root, ui.PANEL, height=37)
        bottom.pack(side="bottom", fill="x")
        bottom.pack_propagate(False)
        self.signal = ui.label(bottom, "●", ui.ACCENT, 14)
        self.signal.pack(side="left", padx=(20, 9))
        self.xy = ui.label(bottom, "X  —    Y  — ", ui.MUTED, 12, mono=True)
        self.xy.pack(side="right", padx=20)
        self.status_label = ui.label(bottom, "", ui.SOFT, 12)
        self.status_label.pack(side="left")
        self.progress = tk.Canvas(root, height=2, bg=ui.LINE, bd=0, highlightthickness=0)
        self.progress.pack(side="bottom", fill="x")
        body = ui.block(root, ui.LINE)
        body.pack(fill="both", expand=True)
        self.left = ui.block(body, ui.PANEL, width=258)
        self.left.pack(side="left", fill="y", padx=(0, 1))
        self.left.pack_propagate(False)
        self.right = ui.block(body, ui.PANEL, width=304)
        self.right.pack(side="right", fill="y", padx=(1, 0))
        self.right.pack_propagate(False)
        center = ui.block(body, ui.BG)
        center.pack(fill="both", expand=True)
        self.build_left()
        self.build_center(center)
        self.build_right()
        root.bind_all("<MouseWheel>", self.scroll_panel, add=True)
        root.bind("<Configure>", self.responsive)

    def responsive(self, event):
        if event.widget is not self.root or event.height < 100:
            return
        compact = event.height < 769
        if compact == self.compact:
            return
        self.compact = compact
        for row in self.setting_rows:
            row.pack_configure(pady=0 if compact else 4)
        for head in self.heads:
            head.pack_configure(pady=(6, 5) if compact else (17, 12))
        self.snap_btn.pack_configure(pady=(2, 4) if compact else (5, 16))
        self.prompt_row.pack_configure(pady=(0, 3) if compact else (0, 16))
        self.mini.pack_configure(pady=4 if compact else 17)
        self.summary.pack_configure(side="bottom")
        for card, _ in self.files:
            card.pack_configure(pady=(0, 3 if compact else 9))
        self.add_btn.pack_configure(pady=(0, 4 if compact else 10))
        self.draw_layers()

    def build_left(self):
        panel = self.left
        self.heading(panel, "source", "photo")
        self.files = []
        for key, action in [("normal", self.open_normal), ("ref", self.open_ref)]:
            card = self.card(panel, 76)
            card.pack(fill="x", padx=13, pady=(0, 9))
            card.bind("<Button-1>", lambda e, fn=action: fn())
            card.bind("<Configure>", lambda e: self.sources())
            self.files.append((card, key))
        ui.block(panel, height=7).pack()
        ui.rule(panel)
        self.count = self.heading(panel, "layers", "layers", ui.BLUE)
        self.add_btn = self.button(panel, "add", self.add_layer, "plus", kind="add", height=39, bold=True)
        self.add_btn.pack(fill="x", padx=13, pady=(0, 10))
        self.summary = summary = ui.block(panel)
        summary.pack(side="bottom", fill="x")
        ui.rule(summary)
        self.mini = tk.Label(summary, bd=0, bg=ui.WORK)
        self.mini.pack(side="left", padx=(17, 15), pady=17)
        summary_text = ui.block(summary)
        summary_text.pack(side="left")
        self.area_name = ui.label(summary_text, "", ui.SOFT, 12)
        self.area_name.pack(anchor="w")
        self.area = ui.label(summary_text, "", ui.ACCENT, 22, True, True)
        self.area.pack(anchor="w")
        self.area_px = ui.label(summary_text, "", ui.MUTED, 12, mono=True)
        self.area_px.pack(anchor="w")
        self.listing = ui.ScrollPane(panel)
        self.listing.pack(fill="both", expand=True, padx=13)

    def build_center(self, center):
        row = ui.block(center, height=56)
        row.pack(fill="x")
        row.pack_propagate(False)
        self.views = {}
        for key, glyph, width in [("edit", "pen", 73), ("paste", "eye", 96), ("mask", "mask", 76), ("result", "photo", 82)]:
            b = self.button(row, key, lambda k=key: self.show(k), glyph, kind="flat", width=width, size=12, bold=True)
            b.pack(side="left", padx=(10 if key == "edit" else 1, 0))
            self.views[key] = b
        self.redo_btn = self.button(row, "", lambda: self.history(True), "redo", kind="flat")
        self.redo_btn.pack(side="right", padx=(0, 10))
        self.undo_btn = self.button(row, "", self.history, "undo", kind="flat")
        self.undo_btn.pack(side="right")
        ui.rule(center)
        tools = ui.block(center, height=54)
        tools.pack(side="bottom", fill="x")
        tools.pack_propagate(False)
        self.tools = {}
        for key, glyph, width in [("draw", "pen", 80), ("erase", "eraser", 83), ("shape", "stamp", 99)]:
            b = self.button(tools, key, lambda k=key: self.set_tool(k), glyph, kind="flat", width=width, size=12)
            b.pack(side="left", padx=(9 if key == "draw" else 0, 0))
            self.tools[key] = b
        self.clear_btn = self.button(tools, "", self.clear_region, "trash", kind="flat")
        self.clear_btn.pack(side="right", padx=(0, 9))
        self.brush = ui.Slider(tools, 1, 60, 1, self.radius, "{} px", lambda v: setattr(self, "radius", v), 54, 48)
        self.brush.pack(fill="x", expand=True, side="right", padx=(6, 8))
        self.caption(tools, "radius", ui.MUTED, 12).pack(side="right", padx=(6, 0))
        bar = ui.block(center, ui.WORK, height=41)
        bar.pack(side="bottom", fill="x", pady=(0, 1))
        bar.pack_propagate(False)
        self.dimensions = ui.label(bar, "", ui.MUTED, 12, mono=True)
        self.dimensions.pack(side="left", padx=16)
        self.comparing = False
        self.compare_btn = self.button(bar, "compare", lambda: None, "eye", width=134, kind="add", size=12)
        for key in ("<ButtonPress-1>", "<KeyPress-space>"):
            self.compare_btn.bind(key, lambda e: self.compare(True))
        for key in ("<ButtonRelease-1>", "<KeyRelease-space>", "<FocusOut>"):
            self.compare_btn.bind(key, lambda e: self.compare(False))
        self.canvas = Workspace(center, self)
        self.canvas.pack(fill="both", expand=True)
        self.welcome = ui.block(self.canvas)
        self.button(self.welcome, "open", self.open_normal, "folder", kind="primary", width=141, height=43,
                    bold=True).pack(side="left", padx=5)
        if self.has_demo:
            self.button(self.welcome, "demo", self.open_demo, "layers", width=136, height=43).pack(side="left", padx=5)
        if self.has_pcb:
            self.button(self.welcome, "demo_pcb", lambda: self.open_demo(True), "layers", width=144, height=43).pack(side="left", padx=5)
        self.button(bar, "reset", self.canvas.fit, "fit", kind="flat", width=96, size=12).pack(side="right", padx=(3, 6))
        self.button(bar, "", lambda: self.canvas.magnify(1.2), "plus", kind="flat", width=29).pack(side="right")
        self.zoom_label = ui.label(bar, "100%", ui.SOFT, 12, mono=True, width=6)
        self.zoom_label.pack(side="right")
        self.button(bar, "", lambda: self.canvas.magnify(1/1.2), "minus", kind="flat", width=29).pack(side="right")

    def compare(self, held):
        if self.view == "result" and not self.busy and self.comparing != held:
            self.comparing = held
            self.canvas.render()
            self.draw_details()
        return "break"

    def build_right(self):
        actions = ui.block(self.right)
        actions.pack(side="bottom", fill="x")
        ui.rule(actions)
        self.preview_btn = self.button(actions, "preview", lambda: self.show("paste"), "eye", width=100, height=45)
        self.preview_btn.pack(side="left", padx=(14, 7), pady=14)
        self.go = self.button(actions, "generate", self.generate, "spark", kind="primary", height=45, size=14, bold=True)
        self.go.pack(side="left", fill="x", expand=True, padx=(0, 14))
        self.inspector = ui.ScrollPane(self.right)
        self.inspector.pack(fill="both", expand=True)
        panel = self.inspector.inner
        self.badge = self.heading(panel, "placement", "sliders")
        for key, title in [("fit", "fit"), ("context", "context"), ("color_match", "color")]:
            row = self.setting(panel, title)
            box = ttk.Combobox(row, state="readonly", font=ui.font(12), width=18)
            box.pack(side="right", fill="x", expand=True)
            box.bind("<<ComboboxSelected>>", lambda e, k=key: self.set_param(k, CHOICES[k][0][e.widget.current()]))
            box.bind("<MouseWheel>", self.scroll_panel)
            self.boxes[key] = box
        self.slider(panel, "scale", 0.3, 3., .05, 1., "{:.2f}×")
        self.slider(panel, "angle", -180, 180, 1, 0, "{}°")
        self.snap_btn = self.button(panel, "snap", lambda: self.set_param("snap", not self.active.snap),
                                    "target", kind="normal", height=32, size=12)
        self.snap_btn.pack(fill="x", padx=18, pady=(5, 16))
        ui.rule(panel)
        self.process = self.heading(panel, "synthesis", "spark", ui.VIOLET)
        # Keep the first generation offline and independent of model weights.
        self.slider(panel, "strength", 0., 1., .05, 0., "{:.2f}")
        self.slider(panel, "anchor", 0., 1., .05, .5, "{:.2f}")
        self.slider(panel, "steps", 10, 100, 1, 50, "{}")
        seedrow = self.setting(panel, "seed")
        self.new_seed = self.button(seedrow, "", self.random_seed, "shuffle", height=32)
        self.new_seed.pack(side="right", padx=(6, 0))
        self.seed_entry = self.entry(seedrow, self.seed)
        self.caption(panel, "prompt").pack(anchor="w", padx=18, pady=(7, 5))
        self.prompt_row = line = ui.block(panel)
        line.pack(fill="x", padx=18, pady=(0, 16))
        self.prompt_entry = self.entry(line, self.prompt)
        self.details = tk.Canvas(panel, width=1, height=148, bd=0, highlightthickness=0, bg=ui.PANEL)

    def draw_details(self):
        c = self.details
        c.delete("all")
        if self.normal is None or self.active.ref is None:
            c.pack_forget()
            return
        c.pack(fill="x")
        # Always compare the reference with the selected view. A plan can be
        # displaced by the context search, so center crops on actual masks.
        ref = self.active.ref
        if self.view == "edit":
            mask = self.active.target()
            target = self.normal.copy()
            cs = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
            cv2.drawContours(target, cs, -1, (71, 228, 202), 1)
            key = "target_crop"
        else:
            mask = self.exports[self.index]["paste_mask"]
            view = "paste" if self.comparing and self.view == "result" else self.view
            key = view + "_crop"
            if view == "mask":
                target = self.plan["paste_mask"].astype(np.uint8)*255
            else:
                target = self.result["image"] if view == "result" else self.plan["composite"]
        c.photos = []
        for px, data, region, title in [(80, ref.image, ref.mask, "source_crop"), (224, target, mask, key)]:
            c.create_text(px, 12, text=self.t(title), fill=ui.SOFT, font=ui.font(13, True))
            if region.any():
                x, y, w, h = cv2.boundingRect(region.astype(np.uint8))
                size = min(S, max(32, int(max(w, h)*1.6)))
                x = max(0, min(S-size, x+(w-size)//2))
                y = max(0, min(S-size, y+(h-size)//2))
                crop = Image.fromarray(data[y:y+size, x:x+size])
                im = ImageTk.PhotoImage(crop.resize((112, 112), Image.Resampling.NEAREST if data.ndim == 2 else Image.Resampling.LANCZOS))
                c.photos.append(im)
                c.create_image(px, 87, image=im)
                c.create_rectangle(px-57, 30, px+56, 143, outline=ui.LINE)
            else:
                ui.rounded(c, px-56, 31, px+56, 143, 6, ui.BG)
                c.create_text(px, 87, text=self.t("blank"), fill=ui.MUTED, font=ui.font(13))

    def entry(self, parent, var):
        box = ui.block(parent, ui.FIELD)
        box.pack(fill="x", expand=True)
        e = tk.Entry(box, textvariable=var, relief="flat", bd=0, bg=ui.FIELD, fg=ui.INK,
                     disabledbackground=ui.FIELD, disabledforeground=ui.FAINT, font=ui.font(13), insertbackground=ui.ACCENT,
                     width=8, highlightthickness=0, selectbackground=ui.TINT, selectforeground=ui.ACCENT)
        e.pack(fill="x", padx=9, pady=7)
        self.entries.append(e)
        return e

    def setting(self, panel, title, width=86):
        row = ui.block(panel)
        self.setting_rows.append(row)
        row.pack(fill="x", padx=18, pady=4)
        left = ui.block(row, width=width, height=26)
        left.pack(side="left")
        left.pack_propagate(False)
        self.caption(left, title, size=13).pack(side="left")
        return row

    def slider(self, panel, key, lo, hi, step, value, fmt):
        row = self.setting(panel, key, 117 if key in ("scale", "angle") else 86)
        self.sliders[key] = ui.Slider(row, lo, hi, step, value, fmt, lambda v: self.set_param(key, v))
        self.sliders[key].pack(side="right", fill="x", expand=True)

    def scroll_panel(self, event):
        for pane in (self.inspector, self.listing):
            if str(event.widget).startswith(str(pane)):
                pane.yview_scroll(-1 if event.delta > 0 else 1, "units")
                return "break"

    def card(self, panel, height):
        return tk.Canvas(panel, height=height, width=1, bg=ui.PANEL, bd=0, highlightthickness=0, cursor="hand2")

    def sources(self):
        for (c, key), path in zip(self.files, (self.normal_path, self.active.ref.path if self.active.ref else None)):
            w = c.winfo_width()
            c.delete("all")
            ui.rounded(c, 1, 1, w-1, 75, 10, ui.FIELD, outline=ui.LINE)
            if path:
                if key == "normal":
                    im = Image.fromarray(self.normal)
                else:
                    ref = self.active.ref
                    pix = ref.image.copy()
                    cs = cv2.findContours(ref.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
                    cv2.drawContours(pix, cs, -1, (64, 243, 215), 4)
                    im = Image.fromarray(pix)
                c.thumb = ImageTk.PhotoImage(im.resize((58, 58), Image.Resampling.LANCZOS))
                caption = f"{path.parent.name}/{path.name}"
            else:
                ui.rounded(c, 9, 9, 67, 67, 6, ui.BG)
                c.thumb = ui.icon("photo" if key == "normal" else "target", ui.MUTED, 25)
                caption = self.t("load")
            c.create_image(38, 38, image=c.thumb)
            c.create_text(78, 26, text=self.t(key), font=ui.font(13, True), fill=ui.INK, anchor="w")
            c.create_text(78, 50, text=caption if len(caption) < 20 else "…" + caption[-17:],
                          font=ui.font(12), fill=ui.SOFT, anchor="w")
            c.action = ui.icon("open" if path else "plus", ui.ACCENT, 15)
            c.create_image(w-16, 17, image=c.action)

    def draw_layers(self):
        while len(self.rows) > len(self.layers):
            self.rows.pop().destroy()
        while len(self.rows) < len(self.layers):
            i = len(self.rows)
            c = self.card(self.listing.inner, 63)
            c.pack(fill="x", pady=(0, 6))
            c.bind("<Configure>", lambda e, i=i: self.draw_row(i))
            c.bind("<Button-1>", lambda e, i=i: self.remove_layer(i) if e.x >= e.widget.winfo_width()-36 else self.select(i))
            self.rows.append(c)
        for i in range(len(self.rows)):
            self.draw_row(i)
        self.count.configure(text=f"{len(self.layers):02d}")
        self.badge.configure(text=self.t("layer", n=self.index+1), fg=self.active.color)
        mask = self.plan["paste_mask"] if self.view != "edit" else np.logical_or.reduce([l.target() for l in self.layers])
        n = int(mask.sum())
        self.area_name.configure(text=self.t("mask_title" if self.view != "edit" else "target_title"))
        self.area.configure(text=f"{n / S**2:.2%}")
        self.area_px.configure(text=f"{n:,} px")
        side = 62 if self.compact else 79
        self.mini.image = ImageTk.PhotoImage(Image.fromarray(mask.astype(np.uint8)*255).resize((side, side)))
        self.mini.configure(image=self.mini.image)

    def draw_row(self, i):
        if i >= len(self.layers):
            return
        layer, c = self.layers[i], self.rows[i]
        active = i == self.index
        c.delete("all")
        w = c.winfo_width()
        ui.rounded(c, 1, 1, w-1, 62, 9, ui.FIELD if active else ui.PANEL, outline=layer.color if active else ui.LINE)
        ui.rounded(c, 11, 13, 47, 49, 7, ui.BG)
        c.create_text(29, 31, text=f"{i+1:02d}", font=ui.font(16, True, True), fill=layer.color)
        title = layer.ref.path.parent.name if layer.ref else self.t("layer", n=i+1)
        if layer.ref:
            title += " / " + layer.ref.path.stem
        c.create_text(58, 21, text=title if len(title) < 18 else title[:14]+"…", fill=ui.INK, font=ui.font(13, True), anchor="w")
        mask = self.exports[i]["paste_mask"] if self.view != "edit" else layer.target()
        area = int(mask.sum())
        desc = self.t("shape" if layer.mode == "shape" else "draw") + "  ·  " + (f"{area:,} px" if area else self.t("blank"))
        c.create_text(58, 43, text=desc, fill=ui.SOFT, font=ui.font(12), anchor="w")
        c.remove_icon = ui.icon("trash", ui.MUTED, 17)
        c.create_image(w-19, 31, image=c.remove_icon)

    def refresh(self):
        layer = self.active
        self.sources()
        self.draw_layers()
        self.draw_details()
        for key, (values, names) in CHOICES.items():
            box = self.boxes[key]
            box.configure(values=[self.t(name) for name in names])
            box.current(values.index(getattr(layer, key)))
            box.configure(state="disabled" if self.busy or key == "fit" and self.tool == "shape" else "readonly")
        for key in ("scale", "angle"):
            self.sliders[key].set(getattr(layer, key))
        for code, button in self.lang_buttons.items():
            button.state(True, self.language == code)
        self.dimensions.configure(text=f"{S} × {S}  px" if self.normal is not None else "")
        self.controls()
        self.canvas.render()

    def controls(self):
        free = not self.busy
        ready = self.normal is not None and free
        layer = self.active
        for name, b in self.views.items():
            b.state((ready and (name != "result" or self.result is not None)) or name == "edit" and free, self.view == name)
        for name, b in self.tools.items():
            b.state(free, self.tool == name)
        self.undo_btn.state(ready and bool(layer.undo))
        self.redo_btn.state(ready and bool(layer.redo))
        self.clear_btn.state(ready and layer.placed)
        self.brush.state(free and self.tool != "shape")
        self.snap_btn.state(free and layer.context == "off" and self.obj_mask is not None,
                            layer.snap and layer.context == "off")
        self.add_btn.state(ready)
        self.preview_btn.state(ready)
        self.go.state(ready)
        self.save_btn.state(free and self.result is not None)
        if self.view == "result" and self.sliders["strength"].value and free:
            self.compare_btn.pack(side="left")
        else:
            self.comparing = False
            self.compare_btn.pack_forget()
        self.new_seed.state(free)
        for e in self.entries:
            e.configure(state="normal" if free else "disabled")
        for key, s in self.sliders.items():
            s.state(free and (key != "angle" or self.tool == "shape"))
        self.process.configure(text=self.t("diffusion" if self.sliders["strength"].value else "paste_only"))
