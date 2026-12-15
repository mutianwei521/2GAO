"""2GAO Defect Studio. Run with gao2/run_app.bat or python gao2/app.py."""
import os
import queue
import secrets
import subprocess
import sys
import threading
import traceback
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox

ROOT = Path(__file__).resolve().parent.parent
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from gao2 import core, editor, studio_ui as ui
from gao2.editor import Layer, Reference, PALETTE, find_mask
from gao2.layers import OverlapError, save_result
from gao2.ui_text import LANGUAGES, translate
from gao2.panels import Panels


class App(Panels):
    def __init__(self, root, *, preferences=None, output=None):
        self.root = root
        self.language_file = preferences or Path(os.environ.get("APPDATA") or Path.home() / ".config") / "2-GAO" / "language.txt"
        try:
            pref = self.language_file.read_text(encoding="utf-8").strip()
        except (OSError, UnicodeError):
            pref = "zh"
        self.language = pref if pref in LANGUAGES else "zh"
        self.output = output or ROOT / "gao2_out" / "app"
        samples = ROOT / "examples" / "studio"
        self.last_dir = samples if samples.is_dir() else ROOT
        self.has_demo = editor.example_available(ROOT)
        self.has_pcb = editor.example_available(ROOT, pcb=True)
        self.layers = [Layer(PALETTE[0])]
        self.index = 0
        self.tool, self.view, self.radius = "draw", "edit", 14
        self.normal = self.normal_path = self.obj_mask = None
        self.plan = self.exports = self.result = self.gen = None
        self.busy = self.unsaved = False
        self.q = queue.Queue()
        self.seed = tk.StringVar(root, "1")
        self.automatic_prompt = "a photo of an object with a defect"
        self.prompt = tk.StringVar(root, self.automatic_prompt)
        self.build()
        self.status("start")
        self.refresh()
        self.seed.trace_add("write", self.generation_changed)
        self.prompt.trace_add("write", self.generation_changed)
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.bind("<Control-z>", lambda e: self.shortcut(e, self.history))
        self.root.bind("<Control-y>", lambda e: self.shortcut(e, lambda: self.history(True)))
        self.root.bind("<Control-n>", lambda e: self.shortcut(e, self.add_layer))
        self.root.bind("<Control-s>", lambda e: self.shortcut(e, self.save))
        self.root.bind("<Control-o>", lambda e: self.shortcut(e, self.open_normal))
        self.root.bind("<Control-Return>", lambda e: self.shortcut(e, self.generate))
        self.poll_id = self.root.after(80, self.poll)
        self.root.bind("<Destroy>", self.stop_polling, add=True)

    def stop_polling(self, event):
        if event.widget is self.root:
            self.root.after_cancel(self.poll_id)

    @property
    def active(self):
        return self.layers[self.index]

    def shortcut(self, e, fn):
        if isinstance(e.widget, tk.Entry) and e.keysym.lower() in ("z", "y"):
            return
        if not self.busy and not self.canvas.drawing:
            fn()
            return "break"

    def close(self):
        key = "busy" if self.busy else "unsaved" if self.unsaved else None
        if key and not messagebox.askyesno(self.t("title"), self.t(key), parent=self.root):
            return
        self.root.destroy()

    def t(self, key, **kwargs):
        return translate(self.language, key, **kwargs)

    def switch_language(self, language):
        if self.language == language:
            return
        self.language = language
        self.root.title(self.t("title"))
        for widget, key in self.labels:
            widget.configure(text=self.t(key))
        for button in self.buttons:
            button.paint()
        self.status(self.status_key, **self.status_args)
        self.refresh()
        try:
            self.language_file.parent.mkdir(parents=True, exist_ok=True)
            self.language_file.write_text(language, encoding="utf-8")
        except OSError:
            pass

    def status(self, key, **args):
        self.status_key, self.status_args = key, args
        text = self.t(key, **args)
        if key == "preview_info" and args.get("count"):
            text += self.t("mismatch", count=args["count"])
        self.signal.configure(fg="#FFAB62" if key in ("error_log", "need_ref", "need_region") else ui.ACCENT)
        self.status_label.configure(text=text)

    def edit_status(self):
        self.status(dict(draw="drawing", erase="erasing", shape="stamping")[self.tool])

    def choose(self, key, folder=None):
        p = filedialog.askopenfilename(parent=self.root, title=self.t(key), initialdir=str(folder or self.last_dir),
             filetypes=[(self.t("images"), "*.png *.jpg *.jpeg *.bmp *.tif *.tiff"), (self.t("all_files"), "*.*")])
        if p:
            self.last_dir = Path(p).parent
            return Path(p)

    def open_normal(self):
        if not self.busy:
            path = self.choose("normal")
            if path:
                self.load_normal(path)

    def open_demo(self, pcb=False):
        if self.busy:
            return
        try:
            load = editor.pcb_example if pcb else editor.example
            if self.load_normal(*load(ROOT)):
                self.status("pcb_ready" if pcb else "demo_ready")
        except (ValueError, OSError) as exc:
            messagebox.showerror(self.t("failed"), str(exc))

    def load_normal(self, path, layers=None):
        if self.busy:
            return
        if any(l.has_content for l in self.layers) and not messagebox.askyesno(self.t("normal"), self.t("replace")):
            return
        try:
            normal = core.load_rgb(path).copy()
            mask_path = find_mask(path)
            obj = core.load_mask(mask_path) if mask_path else None
        except (ValueError, OSError) as exc:
            messagebox.showerror(self.t("failed"), str(exc))
            return
        self.normal, self.normal_path = normal, Path(path)
        self.obj_mask = obj if obj is not None and obj.any() else None
        self.layers = layers or [Layer(PALETTE[0], self.active.ref)]
        self.index = 0
        self.tool = self.active.mode
        self.invalidate()
        self.auto_prompt()
        self.canvas.fit()
        self.status("opened" if self.active.ref is None else "drawing")
        self.refresh()
        return True

    def open_ref(self):
        if self.busy:
            return
        path = self.choose("ref")
        if not path:
            return
        mask = find_mask(path)
        if mask is None and path.stem.endswith("_image"):
            saved = path.with_name(path.stem[:-6] + "_mask.png")
            mask = saved if saved.is_file() else None
        if mask is None:
            mask = self.choose("mask_dialog", path.parent)
        if not mask:
            return
        try:
            self.set_reference(Reference.load(path, mask))
        except editor.EmptyMask:
            messagebox.showerror(self.t("ref"), self.t("empty_mask"))
        except (OSError, ValueError) as exc:
            messagebox.showerror(self.t("failed"), str(exc))

    def set_reference(self, reference):
        if self.busy:
            return
        self.active.ref = reference
        self.invalidate()
        self.auto_prompt()
        if self.normal is None:
            self.status("need_normal")
        else:
            self.edit_status()
        self.refresh()

    def auto_prompt(self):
        # Keep a hand-written scene prompt when changing the active donor.
        obj = "object"
        if self.normal_path and self.normal_path.parent.name.lower() in ("good", "normal"):
            obj = self.normal_path.parent.parent.name.replace("_", " ")
        defect = "defect"
        if len(self.layers) == 1 and self.active.ref:
            defect = self.active.ref.path.parent.name.replace("_", " ")
        new = f"a photo of {'an' if obj[:1].lower() in 'aeiou' else 'a'} {obj} with {'an' if defect[:1].lower() in 'aeiou' else 'a'} {defect}"
        was_auto = self.prompt.get() == self.automatic_prompt
        self.automatic_prompt = new
        if was_auto and self.prompt.get() != new:
            self.prompt.set(new)
            self.prompt_entry.xview_moveto(0)

    def invalidate(self):
        self.plan = self.exports = self.result = None
        self.unsaved = False
        self.view = "edit"
        self.progress.delete("all")

    def generation_changed(self, *_):
        if self.busy:
            return
        if self.result is not None:
            self.result = None
            self.unsaved = False
            self.progress.delete("all")
            if self.view == "result":
                self.view = "paste"
            self.describe_plan()
            self.draw_details()
            self.canvas.render()
        self.controls()

    def set_param(self, key, value):
        if self.busy:
            return
        if key in ("strength", "anchor", "steps"):
            self.generation_changed()
            return
        if getattr(self.active, key) != value:
            setattr(self.active, key, value)
            self.invalidate()
            self.edit_status()
            self.refresh()

    def random_seed(self):
        self.seed.set(str(secrets.randbelow(2**31)))

    def add_layer(self):
        if self.busy or self.normal is None:
            return
        for i, layer in enumerate(self.layers):
            if not layer.placed:
                self.select(i)
                self.status("need_region")
                return
        used = {l.color for l in self.layers}
        color = next((c for c in PALETTE if c not in used), PALETTE[len(self.layers) % len(PALETTE)])
        self.layers.append(Layer(color, self.active.ref, mode=self.active.mode))
        self.invalidate()
        self.select(len(self.layers)-1)
        self.auto_prompt()
        self.status("added", n=self.index+1)

    def select(self, i):
        if self.busy:
            return
        self.index = i
        self.tool = self.active.mode
        if self.view == "edit":
            self.edit_status()
        self.refresh()
        self.listing.reveal(self.rows[i])

    def remove_layer(self, i):
        if self.busy:
            return
        if self.layers[i].has_content and not messagebox.askyesno(self.t("delete"), self.t("delete_confirm", n=i+1)):
            return
        if len(self.layers) == 1:
            self.layers[0] = Layer(PALETTE[0])
        else:
            self.layers.pop(i)
        self.invalidate()
        self.select(min(self.index - int(i < self.index), len(self.layers)-1))
        self.auto_prompt()

    def set_tool(self, tool):
        if self.busy:
            return
        mode = "shape" if tool == "shape" else "draw"
        if self.active.mode != mode:
            self.active.checkpoint()
            self.active.mode = mode
            self.invalidate()
        self.view, self.tool = "edit", tool
        self.edit_status()
        self.refresh()

    def clear_region(self):
        if not self.busy and self.active.placed:
            self.active.clear()
            self.invalidate()
            self.edit_status()
            self.refresh()

    def history(self, forward=False):
        if self.busy or not (self.active.redo if forward else self.active.undo):
            return
        self.active.history(forward)
        self.tool = self.active.mode
        self.invalidate()
        self.edit_status()
        self.refresh()

    def ensure_plan(self):
        if self.normal is None:
            self.status("need_normal")
            return False
        if self.plan is not None:
            return True
        try:
            self.root.configure(cursor="watch")
            self.root.update_idletasks()
            self.plan, self.exports = editor.prepare(self.normal, self.obj_mask, self.layers)
            return True
        except editor.LayerError as exc:
            self.select(exc.index)
            message = self.t("layer_error", n=exc.index+1, message=self.t(exc.key, detail=exc.detail))
        except OverlapError as exc:
            self.select(exc.second-1)
            message = self.t("collision", first=exc.first, second=exc.second, pixels=exc.pixels)
        except Exception as exc:
            traceback.print_exc()
            message = str(exc)
        finally:
            self.root.configure(cursor="")
        messagebox.showwarning(self.t("preview"), message)
        return False

    def describe_plan(self):
        infos = [layer["metadata"]["info"] for layer in self.exports]
        moved = sum(bool((i.get("context") or {}).get("moved")) or any(i.get("snap_shift", ())) for i in infos)
        count = sum((i.get("context_diff") or 0) >= 30 for i in infos)
        mask = self.plan["paste_mask"]
        self.status("preview_info", area=100*mask.mean(), pixels=mask.sum(), moved=moved, count=count)

    def show(self, view):
        if self.busy:
            return
        if view in ("paste", "mask"):
            if not self.ensure_plan():
                return
            self.describe_plan()
        elif view == "result":
            if self.result is None:
                return
            self.status("done", n=len(self.layers), seconds=self.result["seconds"])
        else:
            self.edit_status()
        self.view = view
        self.refresh()

    def generate(self):
        if self.busy:
            return
        try:
            seed = int(self.seed.get() or 0)
            if not -(2**63) <= seed < 2**64:
                raise ValueError
        except ValueError:
            messagebox.showwarning(self.t("generate"), self.t("invalid_seed"))
            return
        if not self.ensure_plan():
            return
        args = {k: self.sliders[k].value for k in ("strength", "anchor", "steps")}
        args.update(prompt=self.prompt.get(), seed=seed, zoom=1 if len(self.layers)>1 else "auto")
        self.busy = True
        self.view = "paste"
        self.progress.delete("all")
        self.status("loading" if self.gen is None and args["strength"] else "generating")
        self.refresh()
        threading.Thread(target=self.work, args=(self.plan, args), daemon=True).start()

    def work(self, plan, args):
        try:
            if args["strength"] <= 0:
                result = dict(core.paste_only(plan), seconds=0.0, info=dict(plan["info"], **args))
            else:
                if self.gen is None:
                    self.gen = core.Gao2Generator(log=lambda message: print(message, flush=True))
                self.q.put(("status", "generating"))
                result = self.gen.generate(plan, progress=lambda i, n: self.q.put(("progress", i/n)), **args)
                result["info"]["zoom"] = args["zoom"]
            self.q.put(("done", result))
        except Exception:
            self.q.put(("error", traceback.format_exc()))

    def poll(self):
        try:
            while True:
                kind, val = self.q.get_nowait()
                if kind == "status":
                    self.status(val)
                elif kind == "progress":
                    self.progress.delete("all")
                    self.progress.create_line(0, 1, val*self.progress.winfo_width(), 1, fill=ui.ACCENT, width=2)
                elif kind == "done":
                    self.result, self.busy, self.unsaved = val, False, True
                    self.progress.delete("all")
                    self.show("result")
                elif kind == "error":
                    self.busy = False
                    self.progress.delete("all")
                    print(val, flush=True)
                    self.status("error_log")
                    self.refresh()
                    messagebox.showerror(self.t("failed"), self.t("error_log") + "\n\n" + val[-1200:])
        except queue.Empty:
            pass
        self.poll_id = self.root.after(80, self.poll)

    def save(self):
        if self.busy or self.result is None:
            return
        try:
            path = save_result(self.output, self.result, self.normal_path, self.exports)
        except (OSError, ValueError, TypeError) as exc:
            messagebox.showerror(self.t("failed"), str(exc))
            return
        self.unsaved = False
        self.status("saved", n=len(self.layers))
        return path

    def open_folder(self):
        try:
            self.output.mkdir(parents=True, exist_ok=True)
            if os.name == "nt":
                os.startfile(str(self.output))
            else:
                command = "open" if sys.platform == "darwin" else "xdg-open"
                subprocess.Popen([command, str(self.output)])
        except OSError as exc:
            messagebox.showerror(self.t("failed"), str(exc))


def main():
    root = tk.Tk()
    brand = ui.icon("logo", size=48)
    root.iconphoto(True, brand)
    app = App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
