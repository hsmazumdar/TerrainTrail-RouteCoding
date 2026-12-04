"""Interactive viewer for Paper 1 (tkinter). Same library as the headless runner (run.py).

  python gui.py                      start the viewer
  python gui.py --prior results/prior_128.json     start with a trained shared prior loaded

Use: choose size, family and seed -> Generate. Click a fork for the start, then any node for the goal
(or press Random pair). Choose prior / scheme / beta / noise -> Encode. Then Run robot to watch it walk the
instruction: green = walking, red = walking back to the last checkpoint after a failed check.
"""
from __future__ import annotations

import argparse
import math
import os
import random
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from trailphrase import nav                                  # noqa: E402
from trailphrase.encoder import choose, plan                 # noqa: E402
from trailphrase.experiments import load_prior               # noqa: E402
from trailphrase.experiments_util import sample_pairs        # noqa: E402
from trailphrase.ranker import Ranker, training_samples      # noqa: E402
from trailphrase.robot import RobotParams, decode            # noqa: E402
from trailphrase.terrain import FAMILIES, generate_canvas    # noqa: E402
from trailphrase.vocab import learn_vocab                    # noqa: E402

VIEW = 640
GRADE_RGB = np.array([[30, 150, 40], [230, 150, 0], [200, 30, 30]], np.uint8)
TERRAIN = np.array([[40, 70, 160], [70, 150, 200], [120, 190, 120], [200, 200, 130], [160, 120, 90], [240, 240, 240]], float)


def colormap(v):
    v = np.clip(v, 0, 1) * (len(TERRAIN) - 1)
    i = np.minimum(v.astype(int), len(TERRAIN) - 2)
    f = (v - i)[..., None]
    return (TERRAIN[i] * (1 - f) + TERRAIN[i + 1] * f).astype(np.uint8)


def to_photo(rgb: np.ndarray, zoom: int) -> tk.PhotoImage:
    h, w, _ = rgb.shape
    ppm = b"P6 %d %d 255\n" % (w, h) + rgb.tobytes()
    img = tk.PhotoImage(data=ppm, format="PPM")
    return img.zoom(zoom, zoom) if zoom > 1 else img


class App:
    def __init__(self, root, prior_path=None):
        self.root = root
        root.title("Paper 1 - Segmented route instructions on natural terrain")
        self.cv = None
        self.voc_local = self.voc_goal = None
        self.start = self.goal = self.start_in = None
        self.ins = None
        self.anim = None
        self._build_ui()
        if prior_path:
            self._load_prior(prior_path)

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        self.canvas = tk.Canvas(self.root, width=VIEW, height=VIEW, bg="black", highlightthickness=0)
        self.canvas.grid(row=0, column=0, rowspan=2, sticky="nw")
        self.canvas.bind("<Button-1>", self._click)
        p = ttk.Frame(self.root, padding=8)
        p.grid(row=0, column=1, sticky="nw")
        r = 0

        def row(label, widget):
            nonlocal r
            ttk.Label(p, text=label).grid(row=r, column=0, sticky="w", pady=2)
            widget.grid(row=r, column=1, sticky="we", pady=2)
            r += 1

        self.size = tk.StringVar(value="128")
        row("Canvas size", ttk.Combobox(p, textvariable=self.size, values=["128", "256"], width=10, state="readonly"))
        self.family = tk.StringVar(value=FAMILIES[0])
        row("Terrain family", ttk.Combobox(p, textvariable=self.family, values=FAMILIES, width=10, state="readonly"))
        self.seed = tk.IntVar(value=1)
        row("Seed", ttk.Spinbox(p, from_=0, to=99999, textvariable=self.seed, width=10))
        ttk.Button(p, text="Generate canvas", command=self.generate).grid(row=r, column=0, columnspan=2, sticky="we", pady=4)
        r += 1
        ttk.Separator(p).grid(row=r, column=0, columnspan=2, sticky="we", pady=4)
        r += 1
        ttk.Button(p, text="Load shared prior...", command=self._load_prior).grid(row=r, column=0, sticky="we")
        ttk.Button(p, text="Quick-train prior", command=self.quick_prior).grid(row=r, column=1, sticky="we")
        r += 1
        self.prior_label = ttk.Label(p, text="Prior: fixed rules (no learned ranker)", foreground="gray")
        self.prior_label.grid(row=r, column=0, columnspan=2, sticky="w")
        r += 1
        ttk.Separator(p).grid(row=r, column=0, columnspan=2, sticky="we", pady=4)
        r += 1
        self.prior = tk.StringVar(value="auto")
        row("Prior mode", ttk.Combobox(p, textvariable=self.prior, values=["local", "goal", "auto"], width=10, state="readonly"))
        self.scheme = tk.StringVar(value="opt")
        row("Checkpoints", ttk.Combobox(p, textvariable=self.scheme, values=["single", "equal:2", "equal:3", "equal:4", "every", "opt"],
                                        width=10, state="readonly"))
        self.beta = tk.DoubleVar(value=1.0)
        row("beta (bits per energy)", ttk.Entry(p, textvariable=self.beta, width=10))
        self.check = tk.IntVar(value=2)
        row("Check (0 none, 1 turns, 2 turns + stretches)", ttk.Spinbox(p, from_=0, to=3, textvariable=self.check, width=10))
        ttk.Button(p, text="Random pair", command=self.random_pair).grid(row=r, column=0, sticky="we", pady=4)
        ttk.Button(p, text="Encode", command=self.encode).grid(row=r, column=1, sticky="we", pady=4)
        r += 1
        ttk.Separator(p).grid(row=r, column=0, columnspan=2, sticky="we", pady=4)
        r += 1
        self.slip = tk.DoubleVar(value=0.05)
        self.miss = tk.DoubleVar(value=0.05)
        self.drift = tk.DoubleVar(value=0.0)
        for lab, var, hi in (("Slip probability", self.slip, 0.3), ("Fork-miss probability", self.miss, 0.3),
                             ("Heading drift (rad/step)", self.drift, 0.1)):
            row(lab, tk.Scale(p, variable=var, from_=0, to=hi, resolution=0.005, orient="horizontal", length=150))
        self.speed = tk.IntVar(value=8)
        row("Animation speed", tk.Scale(p, variable=self.speed, from_=1, to=40, orient="horizontal", length=150))
        ttk.Button(p, text="Run robot", command=self.run_robot).grid(row=r, column=0, sticky="we", pady=4)
        ttk.Button(p, text="Run 100 trials", command=self.run_many).grid(row=r, column=1, sticky="we", pady=4)
        r += 1
        self.info = tk.Text(self.root, width=58, height=16, wrap="word", font=("Consolas", 9))
        self.info.grid(row=1, column=1, sticky="nsew", padx=8, pady=4)
        self.status = ttk.Label(self.root, text="Generate a canvas to start.", anchor="w")
        self.status.grid(row=2, column=0, columnspan=2, sticky="we", padx=6, pady=4)

    def say(self, text):
        self.status.config(text=text)
        self.root.update_idletasks()

    def write(self, text):
        self.info.delete("1.0", "end")
        self.info.insert("end", text)

    # ------------------------------------------------------------------ prior
    def _load_prior(self, path=None):
        path = path or filedialog.askopenfilename(title="Shared prior (prior_*.json from run.py)",
                                                  filetypes=[("Prior", "prior_*.json"), ("JSON", "*.json")])
        if not path:
            return
        rk, voc = load_prior(path)
        nav.set_ranker(rk)
        self.voc_local, self.voc_goal = voc["local"][64], voc["goal"][64]
        self.prior_label.config(text=f"Prior: {os.path.basename(path)}", foreground="black")
        self.say("Shared prior loaded.")

    def quick_prior(self):
        n = int(self.size.get())
        self.say("Training a quick prior on 5 canvases (one per family)...")
        rng = random.Random(5)
        cvs = [generate_canvas(f, 9000 + i, n=n) for i, f in enumerate(FAMILIES)]
        nav.set_ranker(None)
        rk = Ranker.fit(training_samples(cvs, 30, rng))
        nav.set_ranker(rk)
        from trailphrase.experiments import corpora
        loc, gol = corpora(cvs, 30, random.Random(6))
        self.voc_local, self.voc_goal = learn_vocab(loc, 64), learn_vocab(gol, 64)
        self.prior_label.config(text="Prior: quick-trained (5 canvases)", foreground="black")
        self.say("Quick prior ready.")

    def _vocab(self):
        if self.voc_local is None:
            self.voc_local = learn_vocab([["D"]], 6)
            self.voc_goal = self.voc_local
        return self.voc_local, self.voc_goal

    # ------------------------------------------------------------------ canvas
    def generate(self):
        n = int(self.size.get())
        self.say(f"Generating {self.family.get()} {n}x{n} ...")
        self.cv = generate_canvas(self.family.get(), int(self.seed.get()), n=n)
        self.zoom = max(1, VIEW // n)
        self.start = self.goal = self.ins = None
        self._draw_base()
        k = self.cv.node_kind
        self.say(f"{self.cv.name}: {k.count('fork')} forks, {k.count('end')} dead ends. Click a fork for the start.")

    def _draw_base(self):
        cv = self.cv
        e = cv.effort
        rgb = colormap((e - np.percentile(e, 2)) / (np.percentile(e, 98) - np.percentile(e, 2) + 1e-9))
        rgb = (rgb * 0.55).astype(np.uint8)
        ys, xs = np.nonzero(cv.trail)
        rgb[ys, xs] = GRADE_RGB[cv.grade[ys, xs]]
        self.photo = to_photo(rgb, self.zoom)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, image=self.photo, anchor="nw")
        z = self.zoom
        for (x, y), kind in zip(cv.node_cell, cv.node_kind):
            if kind == "fork":
                self.canvas.create_oval(x * z, y * z, x * z + z, y * z + z, outline="white", tags="node")

    def _xy(self, cell):
        z = self.zoom
        return cell[0] * z + z / 2, cell[1] * z + z / 2

    def _nearest(self, px, py, forks_only):
        best, bd = None, 1e18
        for i, ((x, y), k) in enumerate(zip(self.cv.node_cell, self.cv.node_kind)):
            if forks_only and k != "fork":
                continue
            cx, cy = self._xy((x, y))
            d = (cx - px) ** 2 + (cy - py) ** 2
            if d < bd:
                best, bd = i, d
        return best

    def _click(self, ev):
        if self.cv is None:
            return
        if self.start is None or self.goal is not None:
            self.start, self.goal, self.ins = self._nearest(ev.x, ev.y, True), None, None
            self.start_in = self.cv.adj[self.start][0][0]
            self._draw_base()
            self._mark(self.start, "S", "cyan")
            self.say("Start set. Click any node for the goal.")
        else:
            self.goal = self._nearest(ev.x, ev.y, False)
            self._mark(self.goal, "G", "magenta")
            self.say("Goal set. Press Encode.")

    def _mark(self, node, text, colour):
        x, y = self._xy(self.cv.node_cell[node])
        self.canvas.create_oval(x - 7, y - 7, x + 7, y + 7, fill=colour, outline="black", tags="mark")
        self.canvas.create_text(x, y, text=text, font=("Arial", 8, "bold"), tags="mark")

    def random_pair(self):
        if self.cv is None:
            self.generate()
        got = sample_pairs(self.cv, 1, random.Random())
        if not got:
            return
        self.start, self.goal, self.start_in, _ = got[0]
        self._draw_base()
        self._mark(self.start, "S", "cyan")
        self._mark(self.goal, "G", "magenta")
        self.encode()

    # ------------------------------------------------------------------ encode / run
    def encode(self):
        if self.cv is None or self.start is None or self.goal is None:
            messagebox.showinfo("Encode", "Generate a canvas and choose a start and goal first.")
            return
        voc_l, voc_g = self._vocab()
        self.say("Planning (simulating candidate segments)...")
        pl = plan(self.cv, self.start, self.goal, self.start_in, voc_l, check_level=int(self.check.get()),
                  prior=self.prior.get(), vocab_goal=voc_g, M=16, rng=random.Random(1),
                  simulate=self.scheme.get() == "opt")
        if pl is None:
            messagebox.showinfo("Encode", "No route between these nodes.")
            return
        self.ins = choose(pl, self.scheme.get(), float(self.beta.get()), cv=self.cv, voc=voc_l)
        self._draw_route()
        lines = [f"Route: {len(pl.edges)} forks, least-effort energy {pl.route_energy:.1f}",
                 f"Instruction: {self.ins.bits:.1f} bits in {len(self.ins.segments)} segment(s)", ""]
        for i, sg in enumerate(self.ins.segments):
            vec = f"vector bearing {sg.vec[0]}/{2 ** nav.QB} dist bin {sg.vec[1]}" if sg.vec else "no vector"
            lines.append(f"Seg {i + 1}: forks {sg.start_idx}->{sg.end_idx}  {sg.bits:5.1f} bits  {vec}")
            lines.append(f"   decisions: {' '.join(sg.tokens)}   check: {sg.exp_check}")
        self.write("\n".join(lines))
        self.say("Encoded. Press Run robot.")

    def _draw_route(self):
        self.canvas.delete("route")
        cells = nav.route_cells(self.cv, self.ins.nodes, self.ins.edges)
        pts = [c for cell in cells for c in self._xy(cell)]
        if len(pts) >= 4:
            self.canvas.create_line(*pts, fill="white", width=2, dash=(4, 3), tags="route")
        for sg in self.ins.segments[:-1]:
            x, y = self._xy(self.cv.node_cell[self.ins.nodes[sg.end_idx]])
            self.canvas.create_rectangle(x - 6, y - 6, x + 6, y + 6, outline="yellow", width=2, tags="route")
        self.canvas.tag_raise("mark")

    def _params(self):
        return RobotParams(p_slip=float(self.slip.get()), p_miss=float(self.miss.get()),
                           check_level=int(self.check.get()), drift=float(self.drift.get()))

    def run_robot(self):
        if self.ins is None:
            self.encode()
            if self.ins is None:
                return
        if self.anim:
            self.root.after_cancel(self.anim)
        self.canvas.delete("walk")
        ep = decode(self.cv, self.ins.segments, self.start, self.start_in, self.goal, self._params(), random.Random())
        segs = []
        for kind, frm, eid in ep.trace:
            cells = [self.cv.node_cell[frm]] + self.cv.edge_cells_from(eid, frm)
            e = self.cv.edges[eid]
            cells.append(self.cv.node_cell[e.b if frm == e.a else e.a])
            if kind == "retrace":
                cells = cells[::-1]
            segs.append((kind, cells))
        self._animate(segs, 0, 0, ep)

    def _animate(self, segs, si, ci, ep):
        step = int(self.speed.get())
        while step > 0 and si < len(segs):
            kind, cells = segs[si]
            if ci + 1 < len(cells):
                a, b = self._xy(cells[ci]), self._xy(cells[ci + 1])
                self.canvas.create_line(*a, *b, fill="lime" if kind == "walk" else "red", width=3, tags="walk")
                ci += 1
                step -= 1
            else:
                si, ci = si + 1, 0
        if si < len(segs):
            self.anim = self.root.after(30, self._animate, segs, si, ci, ep)
        else:
            self.anim = None
            self.say(f"{'ARRIVED' if ep.arrived else 'FAILED'}: energy {ep.energy:.1f} "
                     f"({ep.energy / self.ins.route_energy:.2f} x least-effort), retries {ep.retries}")

    def run_many(self):
        if self.ins is None:
            return
        rp = self._params()
        eps = [decode(self.cv, self.ins.segments, self.start, self.start_in, self.goal, rp, random.Random(k)) for k in range(100)]
        ratios = np.array([e.energy / self.ins.route_energy for e in eps])
        self.say(f"100 trials: arrived {np.mean([e.arrived for e in eps]):.0%}, energy ratio mean {ratios.mean():.2f}, "
                 f"95th pct {np.percentile(ratios, 95):.2f}, worst {ratios.max():.2f}, mean retries {np.mean([e.retries for e in eps]):.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prior", default=None, help="prior_*.json written by run.py")
    a = ap.parse_args()
    root = tk.Tk()
    App(root, a.prior)
    root.mainloop()


if __name__ == "__main__":
    main()
