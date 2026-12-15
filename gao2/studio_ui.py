"""Small native Tk controls shared by the editor panes."""
import tkinter as tk
from tkinter import ttk
from tkinter.font import Font
from functools import lru_cache

from PIL import Image, ImageDraw, ImageTk

BG = "#0B111C"
WORK = "#090F19"
PANEL = "#111B2A"
FIELD = "#1A283B"
HOVER = "#243850"
LINE = "#243348"
INK = "#EFF5FC"
SOFT = "#B4C5DA"
MUTED = "#879EB9"
FAINT = "#5B728E"
ACCENT = "#47E4CA"
DARK = "#042A2B"
TINT = "#143C40"
BLUE = "#76ACFF"
VIOLET = "#B29BFF"
FONT = "Microsoft YaHei UI"
MONO = "Cascadia Mono"


def font(size=13, bold=False, mono=False):
    return (MONO if mono else FONT, -size, "bold" if bold else "normal")


def label(frame, text="", color=INK, size=13, bold=False, mono=False, **kw):
    return tk.Label(frame, text=text, bg=frame["bg"], fg=color, font=font(size, bold, mono),
                    bd=0, padx=0, pady=0, **kw)


def block(parent, bg=None, **kw):
    return tk.Frame(parent, bg=bg or parent["bg"], bd=0, **kw)


def rule(parent):
    block(parent, LINE, height=1).pack(fill="x")


def rounded(c, x, y, x1, y1, r, fill, **kw):
    return c.create_polygon(x+r, y, x1-r, y, x1, y, x1, y+r, x1, y1-r, x1, y1, x1-r, y1,
                            x+r, y1, x, y1, x, y1-r, x, y+r, x, y, smooth=True, fill=fill, **kw)


# Icons are drawn on a 24-point grid and downsampled for sharp edges at small sizes.
PATHS = {
    "layers": ["2 7 12 2 22 7 12 12 2 7", "2 12 12 17 22 12", "2 17 12 22 22 17"],
    "plus": ["4 12 20 12", "12 4 12 20"], "minus": ["4 12 20 12"],
    "folder": ["2 6 2 20 21 20 21 8 11 8 9 5 2 5 2 6", "2 11 21 11"],
    "save": ["12 2 12 15", "7 10 12 15 17 10", "3 15 3 21 21 21 21 15"],
    "photo": ["3 4 21 4 21 20 3 20 3 4", "3 17 8 12 12 16 17 10 21 14", "8 8 9 8 9 9 8 9 8 8"],
    "mask": ["8 3 3 3 3 8", "16 3 21 3 21 8", "8 21 3 21 3 16", "16 21 21 21 21 16", "8 12 12 8 16 12 12 16 8 12"],
    "pen": ["4 16 16 4 20 8 8 20 3 21 4 16", "13 7 17 11", "4 16 8 20"],
    "eraser": ["2 15 14 3 21 10 10 21 8 21 2 15", "7 10 14 17", "10 21 22 21"],
    "trash": ["3 6 21 6", "9 6 9 3 15 3 15 6", "5 6 6 21 18 21 19 6", "10 10 10 17", "14 10 14 17"],
    "undo": ["8 4 3 9 8 14", "3 9 15 9 18 10 20 13 20 16 18 19 16 20 12 20"],
    "redo": ["16 4 21 9 16 14", "21 9 9 9 6 10 4 13 4 16 6 19 8 20 12 20"],
    "sliders": ["2 7 7 7", "7 4 7 10", "10 7 22 7", "2 17 14 17", "17 14 17 20", "17 17 22 17"],
    "spark": ["10 3 12 10 19 12 12 14 10 21 8 14 2 12 8 10 10 3", "19 2 19 7", "16.5 4.5 21.5 4.5"],
    "shuffle": ["2 6 6 6 15 18 21 18", "18 15 21 18 18 21", "2 18 6 18 9 14", "14 8 16 6 21 6", "18 3 21 6 18 9"],
    "fit": ["9 4 4 4 4 9", "15 4 20 4 20 9", "9 20 4 20 4 15", "15 20 20 20 20 15"],
    "check": ["4 12 10 18 21 6"], "open": ["8 5 19 5 19 16", "5 19 19 5"],
    "eye": ["2 12 6 7 12 5 18 7 22 12 18 17 12 19 6 17 2 12"],
    "stamp": ["4 20 20 20","3 17 3 14 9 12 8 6 9 3 15 3 16 6 15 12 21 14 21 17 3 17"],
    "target": ["12 1 12 7", "12 17 12 23", "1 12 7 12", "17 12 23 12"],
}


@lru_cache(maxsize=180)
def icon_image(name, color, size):
    im = Image.new("RGBA", (144, 144))
    d = ImageDraw.Draw(im)
    if name == "logo":
        for y, col in [(9, "#588AFC"), (5, "#21B2DF"), (1, ACCENT)]:
            d.polygon([(12, y*6+29), (72, y*6), (132, y*6+29), (72, y*6+59)], fill=col)
            d.line([(12, y*6+29), (72, y*6+59), (132, y*6+29)], fill=PANEL, width=7)
        d.polygon([(45,35),(81,20),(100,30),(64,46)], fill=DARK)
    else:
        for path in PATHS[name]:
            pts = [round(float(p) * 6) for p in path.split()]
            d.line(pts, fill=color, width=11, joint="curve")
            for i in range(0, len(pts), 2):
                x, y = pts[i:i+2]
                d.ellipse((x-5, y-5, x+5, y+5), fill=color)
        if name in ("eye", "target"):
            a = 55 if name == "eye" else 28
            d.ellipse((a, a, 144-a, 144-a), outline=color, width=11)
    return im.resize((size, size), Image.Resampling.LANCZOS)


def icon(name, color=ACCENT, size=18):
    return ImageTk.PhotoImage(icon_image(name, color, size))


def symbol(frame, name, color=ACCENT, size=18):
    im = icon(name, color, size)
    w = label(frame, image=im)
    w.image = im
    return w


class Button(tk.Canvas):
    def __init__(self, parent, text, command, glyph=None, kind="normal", width=36, height=34,
                 size=13, bold=False):
        super().__init__(parent, width=width, height=height, bg=parent["bg"], bd=0,
                         highlightthickness=0, cursor="hand2", takefocus=1)
        self.text, self.command, self.glyph, self.kind = text, command, glyph, kind
        self.font = Font(self, font=font(size, bold))
        self.enabled, self.hovered, self.selected = True, False, False
        self.bind("<Configure>", self.paint)
        self.bind("<Enter>", lambda e: self.hover(True))
        self.bind("<Leave>", lambda e: self.hover(False))
        self.bind("<ButtonPress-1>", lambda e: self.focus_set() if self.enabled else None)
        self.bind("<ButtonRelease-1>", self.click)
        self.bind("<Return>", self.invoke)
        self.bind("<space>", self.invoke)
        self.bind("<FocusIn>", self.paint)
        self.bind("<FocusOut>", self.paint)

    def click(self, e):
        if 0 <= e.x < self.winfo_width() and 0 <= e.y < self.winfo_height():
            self.invoke()

    def invoke(self, _=None):
        if self.enabled:
            self.command()
        return "break"

    def hover(self, flag):
        self.hovered = flag
        self.paint()

    def state(self, enabled=True, selected=False):
        if (self.enabled, self.selected) != (enabled, selected):
            self.enabled, self.selected = enabled, selected
            self.configure(cursor="hand2" if enabled else "arrow", takefocus=int(enabled))
            self.paint()

    def paint(self, _=None):
        self.delete("all")
        w, h = self.winfo_width(), self.winfo_height()
        if not self.enabled:
            bg, fg = (self["bg"] if self.kind == "flat" else FIELD), FAINT
        elif self.selected:
            bg, fg = TINT, ACCENT
        elif self.kind == "primary":
            bg, fg = ("#75F5DD" if self.hovered else ACCENT), DARK
        elif self.kind == "add":
            bg, fg = ("#205457" if self.hovered else TINT), ACCENT
        elif self.hovered:
            bg, fg = HOVER, INK
        elif self.kind == "flat":
            bg, fg = self["bg"], SOFT
        else:
            bg, fg = FIELD, INK
        rounded(self, 1, 1, w-1, h-1, 8, bg,
                outline=ACCENT if str(self.tk.call("focus")) == str(self) else "")
        txt = self.text() if callable(self.text) else self.text
        x = (w - self.font.measure(txt) - (24 if self.glyph and txt else 0)) / 2
        if self.glyph:
            self.pic = icon(self.glyph, fg, 18)
            self.create_image(x+9 if txt else w/2, h/2, image=self.pic)
            x += 24
        if txt:
            self.create_text(x, h/2, anchor="w", text=txt, fill=fg, font=self.font)


class Slider(tk.Canvas):
    def __init__(self, frame, lo, hi, step, value, fmt, change, width=90, units=50):
        super().__init__(frame, height=27, width=width, bg=frame["bg"], bd=0, highlightthickness=0,
                         cursor="hand2", takefocus=1)
        self.lo, self.hi, self.step, self.value = lo, hi, step, value
        self.fmt, self.change, self.units = fmt, change, units
        self.enabled = True
        self.bind("<Configure>", self.paint)
        self.bind("<FocusIn>", self.paint)
        self.bind("<FocusOut>", self.paint)
        self.bind("<Button-1>", self.drag)
        self.bind("<B1-Motion>", self.drag)
        self.bind("<Left>", lambda e: self.set(self.value-self.step, True))
        self.bind("<Right>", lambda e: self.set(self.value+self.step, True))

    def drag(self, e):
        if self.enabled:
            self.focus_set()
            self.set(self.lo + (e.x-8)/max(1, self.winfo_width()-16-self.units)*(self.hi-self.lo), True)

    def set(self, value, notify=False):
        if notify and not self.enabled:
            return
        v = round(self.lo + round((value-self.lo)/self.step)*self.step, 3)
        v = max(self.lo, min(v, self.hi))
        changed = self.value != v
        self.value = int(v) if self.step == 1 else v
        self.paint()
        if notify and changed:
            self.change(self.value)

    def state(self, enabled):
        self.enabled = enabled
        self.configure(cursor="hand2" if enabled else "arrow", takefocus=int(enabled))
        self.paint()

    def paint(self, _=None):
        self.delete("all")
        w = self.winfo_width()
        x = 8 + (w-self.units-16)*(self.value-self.lo)/(self.hi-self.lo)
        color = ACCENT if self.enabled else FAINT
        self.create_line(8, 14, w-self.units-8, 14, fill=LINE, width=4, capstyle="round")
        self.create_line(8, 14, x, 14, fill=color, width=4, capstyle="round")
        r = 6 if str(self.tk.call("focus")) == str(self) else 5
        self.create_oval(x-r, 14-r, x+r, 14+r, fill=color, outline="")
        self.create_text(w-1, 14, anchor="e", text=self.fmt.format(self.value),
                         fill=INK if self.enabled else FAINT, font=font(12, mono=True))


class ScrollPane(tk.Canvas):
    """Scroll long layer lists and controls without shrinking the drawing area."""
    def __init__(self, parent):
        super().__init__(parent, bg=parent["bg"], bd=0, highlightthickness=0, width=1, height=1)
        self.scroller = ttk.Scrollbar(self, orient="vertical", command=self.yview, style="Slim.Vertical.TScrollbar")
        self.configure(yscrollcommand=self.scroller.set)
        self.inner = block(self)
        self.win = self.create_window(0, 0, window=self.inner, anchor="nw")
        self.bind("<Configure>", self.layout)
        self.inner.bind("<Configure>", self.layout)

    def layout(self, _=None):
        h = max(self.winfo_height(), self.inner.winfo_reqheight())
        overflow = h > self.winfo_height()
        if overflow:
            self.scroller.place(relx=1., rely=0, relheight=1., width=7, anchor="ne")
        else:
            self.scroller.place_forget()
        self.itemconfigure(self.win, width=max(1, self.winfo_width() - (8 if overflow else 0)))
        self.configure(scrollregion=(0, 0, self.winfo_width(), h))
        if h == self.winfo_height():
            self.yview_moveto(0)

    def reveal(self, widget):
        self.update_idletasks()
        y, h = widget.winfo_y(), widget.winfo_height()
        top, tail = self.canvasy(0), self.canvasy(self.winfo_height())
        if y < top or y+h > tail:
            self.yview_moveto(max(0, y if y < top else y+h-self.winfo_height()) / max(1, self.inner.winfo_height()))


def theme(root):
    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure("Slim.Vertical.TScrollbar", troughcolor=PANEL, background=FAINT, gripcount=0,
                    bordercolor=PANEL, darkcolor=FAINT, lightcolor=FAINT, arrowsize=7, arrowcolor=SOFT)
    style.configure("TCombobox", padding=(7, 5), arrowsize=14, foreground=INK,
                    fieldbackground=FIELD, background=FIELD, bordercolor=LINE,
                    darkcolor=FIELD, lightcolor=FIELD, arrowcolor=SOFT)
    style.map("TCombobox", fieldbackground=[("readonly", FIELD)], selectbackground=[("readonly", FIELD)],
              selectforeground=[("disabled", FAINT), ("readonly", INK)],
              foreground=[("disabled", FAINT)], arrowcolor=[("active", ACCENT)],
              bordercolor=[("focus", ACCENT)])
    root.option_add("*TCombobox*Listbox.background", FIELD)
    root.option_add("*TCombobox*Listbox.foreground", INK)
    root.option_add("*TCombobox*Listbox.selectBackground", TINT)
    root.option_add("*TCombobox*Listbox.selectForeground", ACCENT)
    root.option_add("*TCombobox*Listbox.font", font(13))
    root.configure(bg=BG)
