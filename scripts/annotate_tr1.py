"""Local TR1 validation pilot. Run with python scripts/annotate_tr1.py."""
import csv
import hashlib
import json
from pathlib import Path
import tkinter as tk
from tkinter import messagebox
from PIL import Image, ImageTk

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data/working/tr1-camera-v1"
OUTPUT = BASE / "val/review"
STATUS = BASE / "review_status.csv"
LABELS = ["Car", "Truck", "Motorcycle", "Pickup", "Van", "Bus", "Unsure"]
COLORS = ["#61dcff", "#fea152", "#f8df64", "#62eea9", "#ccadff", "#ff99ca", "#ff6666"]
TAGS = {"Car": ["", "taxi"], "Van": ["unknown", "passenger", "cargo"]}
REVIEWER = "MasterDobby"


def queue():
    with (ROOT / "config/ml/tr1-gt-queue.csv").open(encoding="utf-8-sig") as f:
        rows = sorted((r for r in csv.DictReader(f) if r["split"] == "val"),
                      key=lambda r: int(r["priority"]))[:5]
    for r in rows:
        path = (BASE / r["review_image"]).resolve()
        if path.parent != (BASE / "val/images").resolve() or hashlib.sha256(path.read_bytes()).hexdigest() != r["sha256"]:
            raise ValueError(r["review_image"])
    return rows


def save(row, doc, folder=OUTPUT, status=STATUS):
    with status.open(encoding="utf-8-sig", newline="") as f:
        records = list(csv.DictReader(f))
    matches = [r for r in records if all(r[k] == v for k, v in row.items())]
    if len(matches) != 1 or row["split"] != "val" or doc["sha256"] != row["sha256"]:
        raise ValueError("Review queue changed")
    if doc["status"] == "reviewed" and (not doc["reviewer"].strip() or not doc["boxes"]
            or any(b["label"] == "Unsure" or not b.get("class_reviewer") for b in doc["boxes"])):
        raise ValueError("Incomplete review")
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / Path(row["review_image"]).with_suffix(".json").name
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)
    matches[0].update({k: doc[k] for k in ("status", "reviewer", "notes")})
    tmp = status.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    tmp.replace(status)
    # Rebuild the current per-box decisions after edits, including Undo and Delete.
    report = folder.parent / "class_confirmations.csv"
    tmp = report.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow("sha256 draft_index x1 y1 x2 y2 label reviewer scope".split())
        for file in sorted(folder.glob("*.json")):
            review = json.loads(file.read_text(encoding="utf-8"))
            for i, box in enumerate(review["boxes"], 1):
                if box.get("class_reviewer"):
                    writer.writerow([review["sha256"], i, *box["xyxy"], box["label"],
                                     box["class_reviewer"], "class_only"])
    tmp.replace(report)


class Pilot:
    def __init__(self, root):
        self.root = root
        self.rows = queue()
        root.title("TR1   /   Validation     •     Camera 20     /     Human review")
        root.geometry("1200x800")
        root.state("zoomed")
        root.configure(bg="#112234")
        self.bar = tk.Frame(root, bg="#112234", pady=7)
        self.bar.pack(fill="x")
        self.info = tk.Label(self.bar, bg="#112234", fg="white", font=("Segoe UI", 11))
        self.info.pack(side="left", padx=10)
        def btn(parent, text, fn, color="#dce7ed"):
            b = tk.Button(parent, text=text, command=fn, relief="flat", padx=8,
                          bg=color, font=("Segoe UI", 10, "bold"))
            b.pack(side="left", padx=3)
            return b
        btn(self.bar, "< Prev", lambda: self.load(self.i-1))
        btn(self.bar, "Next >", lambda: self.load(self.i+1))
        btn(self.bar, "Full image", self.full)
        btn(self.bar, "Hold", self.hold, "#ffcc85")
        btn(self.bar, "Confirm review", self.confirm, "#62eea9")
        quick = tk.Frame(root, bg="#203951", pady=7)
        quick.pack(fill="x")
        self.progress = tk.Label(quick, bg="#203951", fg="white", width=33,
                                 font=("Segoe UI", 11, "bold"))
        self.progress.pack(side="left")
        self.accept = btn(quick, "Accept", self.approve, "#62eea9")
        btn(quick, "Skip", self.advance, "#ffcc85")
        btn(quick, "Zoom to box", self.focus_box)
        btn(quick, "Show / hide", lambda:self.toggle(None))
        btn(quick, "Redraw", self.redraw)
        tk.Label(quick, text="Select a class below to confirm & advance", bg="#203951",
                 fg="white", font=("Segoe UI",10)).pack(side="left",padx=8)
        tools = tk.Frame(root, bg="#112234", pady=4)
        tools.pack(fill="x")
        self.buttons = []
        for j, label in enumerate(LABELS):
            self.buttons.append(btn(tools, f"{j+1}  {label}", lambda j=j:self.choose(j), COLORS[j]))
            root.bind(str(j+1), lambda e,j=j:self.choose(j))
        btn(tools, "Tag", self.tag)
        btn(tools, "Delete", self.remove)
        btn(tools, "Undo", self.undo)
        root.bind("<Delete>", lambda e:self.remove())
        root.bind("<Control-z>", lambda e:self.undo())
        tk.Label(root, text="Drag to draw   •   Click to select, then Shift + drag to redraw   •   Esc deselects   •   Wheel zoom   •   Right drag pans   •   Space toggles boxes   •   Autosave",
                 bg="#112234", fg="#c4deed", pady=5).pack()
        self.c = tk.Canvas(root, bg="#081321", highlightthickness=0)
        self.c.pack(fill="both", expand=True)
        self.c.bind("<Configure>", self.fit)
        self.c.bind("<Button-1>", self.start)
        self.c.bind("<B1-Motion>", self.drag)
        self.c.bind("<ButtonRelease-1>", self.end)
        self.c.bind("<MouseWheel>", self.zoom)
        self.c.bind("<Button-3>", lambda e:setattr(self,"anchor",(e.x-self.x,e.y-self.y)))
        self.c.bind("<B3-Motion>", self.pan)
        root.bind("<Escape>", lambda e:self.select(None))
        self.tool = 0
        self.visible = True
        root.bind("<space>", self.toggle)
        with STATUS.open(encoding="utf-8-sig") as f:
            pending = {r["sha256"] for r in csv.DictReader(f) if r["status"] in ("draft","pending")}
        self.load(next((i for i,r in enumerate(self.rows) if r["sha256"] in pending),0))

    def full(self):
        self.visible = True
        self.select(None)
        self.fit()

    def redraw(self):
        if self.selected is not None:
            self.replacing = True
            self.visible = True
            self.overlay()

    def focus_box(self):
        if self.selected is None:
            return self.advance()
        self.visible = True
        x,y,u,v = self.doc["boxes"][self.selected]["xyxy"]
        w,h = self.c.winfo_width(),self.c.winfo_height()
        self.z = min(6,w/(3*(u-x)),h/(3*(v-y)))
        self.x,self.y = (w-(u+x)*self.z)/2,(h-(v+y)*self.z)/2
        self.render()

    def advance(self):
        boxes = self.doc["boxes"]
        start = 0 if self.selected is None else self.selected+1
        for n in range(len(boxes)):
            i = (start+n)%len(boxes)
            if not boxes[i].get("class_reviewer"):
                self.select(i)
                self.focus_box()
                return
        self.full()

    def approve(self):
        if self.selected is not None:
            self.choose(LABELS.index(self.doc["boxes"][self.selected]["label"]))

    def toggle(self, event):
        self.visible = not self.visible
        self.overlay()
        return "break"

    def load(self, i):
        if not 0 <= i < len(self.rows):
            return
        self.i = i
        self.visible = True
        self.row = self.rows[i]
        path = BASE / self.row["review_image"]
        self.im = Image.open(path).convert("RGB")
        self.w, self.h = self.im.size
        file = OUTPUT / (path.stem + ".json")
        self.doc = json.loads(file.read_text(encoding="utf-8")) if file.exists() else dict(
            self.row, width=self.w, height=self.h, boxes=[], status="pending", reviewer="", notes="", origin="human")
        if self.doc["sha256"] != self.row["sha256"]:
            raise ValueError("Stale review")
        self.history = []
        self.replacing = False
        self.selected = self.begin = None
        self.fit()
        self.advance()

    def fit(self, event=None):
        if event is not None and self.selected is not None:
            return self.focus_box()
        w,h = self.c.winfo_width(), self.c.winfo_height()
        self.z = min(w/self.w,h/self.h)
        self.x,self.y = (w-self.w*self.z)/2,(h-self.h*self.z)/2
        self.render()

    def render(self):
        c = self.c
        c.delete("all")
        s = 1/self.z
        view = self.im.transform((c.winfo_width(),c.winfo_height()), Image.Transform.AFFINE,
                    (s,0,-self.x*s,0,s,-self.y*s), Image.Resampling.BILINEAR, fillcolor="#081321")
        self.photo = ImageTk.PhotoImage(view)
        c.create_image(0,0,anchor="nw",image=self.photo)
        self.overlay()

    def zoom(self,e):
        z = min(8,max(.2,self.z*(1.3 if e.delta>0 else 1/1.3)))
        self.x,self.y = e.x-(e.x-self.x)*z/self.z,e.y-(e.y-self.y)*z/self.z
        self.z = z
        self.render()

    def pan(self,e):
        self.x,self.y = e.x-self.anchor[0],e.y-self.anchor[1]
        self.render()

    def overlay(self):
        c = self.c
        c.delete("box")
        for j,b in enumerate(self.buttons):
            b.config(relief="sunken" if j==self.tool else "flat", bd=2)
        for j,b in enumerate(self.doc["boxes"]):
            if not self.visible:
                break
            color = COLORS[LABELS.index(b["label"])]
            x,y,u,v = self.screen(b["xyxy"])
            if j==self.selected:
                c.create_rectangle(x-4,y-4,u+4,v+4,outline="white",width=2,tags="box")
            c.create_rectangle(x,y,u,v,outline=color,width=3 if j==self.selected else 1,tags="box")
            if self.z < 1.6 and j != self.selected and u-x < 63:
                continue
            title = f"{j+1} {b['label']} {b['tag']}".strip() + (" OK" if b.get("class_reviewer") else "")
            t = c.create_text(x,max(0,y-17),text=title,anchor="nw",font=("Segoe UI",9,"bold"),tags="box")
            rect = c.create_rectangle(*c.bbox(t), fill=color, outline="",tags="box")
            c.tag_raise(t,rect)
        left = sum(b["label"]=="Unsure" for b in self.doc["boxes"])
        boxes = self.doc["boxes"]
        done = sum(bool(b.get("class_reviewer")) for b in boxes)
        current = boxes[self.selected]["label"] if self.selected is not None else None
        hint = f"Box {self.selected+1}  {current}" if current else "Full image"
        if self.replacing:
            hint = "Drag new bounds"
        self.progress.config(text=f"{done}/{len(boxes)} checked    •    {hint}")
        self.accept.config(text=f"Accept {current or ''}  →", state="normal" if current and current!="Unsure" else "disabled")
        self.info.config(text=f"{self.i+1}/5   {Path(self.row['review_image']).stem}   |   {len(self.doc['boxes'])} boxes   •   {left} unsure   |   {self.doc['status']}   •   {LABELS[self.tool]}")

    def screen(self,coords):
        return [v*self.z+(self.y if i%2 else self.x) for i,v in enumerate(coords)]

    def point(self,e):
        return max(0,min(self.w,round((e.x-self.x)/self.z))),max(0,min(self.h,round((e.y-self.y)/self.z)))

    def start(self,e):
        if not self.visible:
            return
        self.begin = self.point(e)

    def drag(self,e):
        self.c.delete("drag")
        if self.begin:
            self.c.create_rectangle(*self.screen((*self.begin,*self.point(e))),outline=COLORS[self.tool],width=2,tags="drag")

    def end(self,e):
        self.c.delete("drag")
        if not self.begin:
            return
        x,y = self.begin
        self.begin = None
        u,v = self.point(e)
        if min(abs(u-x),abs(v-y)) < 2:
            hits = []
            for i,b in enumerate(self.doc["boxes"]):
                a,bx,d,f = b["xyxy"]
                if a<=x<=d and bx<=y<=f:
                    hits.append(((d-a)*(f-bx),i))
            self.select(min(hits)[1] if hits else None)
            return
        self.snapshot()
        label = LABELS[self.tool]
        coords = [min(x,u),min(y,v),max(x,u),max(y,v)]
        if self.selected is not None and (self.replacing or e.state & 1):
            self.doc["boxes"][self.selected]["xyxy"] = coords
            self.doc["boxes"][self.selected].pop("class_reviewer",None)
        else:
            self.doc["boxes"].append(dict(label=label,tag=TAGS.get(label,[""])[0],xyxy=coords))
        index = self.selected if self.selected is not None and (self.replacing or e.state & 1) else len(self.doc["boxes"])-1
        self.change()
        self.select(index)

    def select(self,i):
        self.replacing = False
        self.selected = i
        if i is not None:
            self.tool = LABELS.index(self.doc["boxes"][i]["label"])
        self.overlay()

    def snapshot(self):
        self.history.append(json.dumps(self.doc["boxes"]))

    def change(self):
        self.doc.update(status="draft",reviewer="")
        self.select(None)
        self.persist()

    def persist(self):
        try:
            save(self.row,self.doc)
        except OSError as e:
            messagebox.showerror("Save failed",str(e))
            raise
        self.overlay()

    def choose(self,j):
        self.tool = j
        if self.selected is not None:
            b = self.doc["boxes"][self.selected]
            self.snapshot()
            if b["label"] != LABELS[j]:
                b.update(label=LABELS[j],tag=TAGS.get(LABELS[j],[""])[0])
            if b["label"] == "Unsure":
                b.pop("class_reviewer",None)
            else:
                b["class_reviewer"] = REVIEWER
            self.doc.update(status="draft",reviewer="")
            self.persist()
            self.advance()
            return
        self.overlay()

    def tag(self):
        if self.selected is None:
            return messagebox.showinfo("Tag","Select a Car or Van first.")
        b = self.doc["boxes"][self.selected]
        tags = TAGS.get(b["label"])
        if tags:
            self.snapshot()
            b["tag"] = tags[(tags.index(b["tag"])+1)%len(tags)]
            self.doc.update(status="draft",reviewer="")
            self.persist()

    def remove(self):
        if self.selected is not None:
            self.snapshot()
            self.doc["boxes"].pop(self.selected)
            self.change()
            self.advance()

    def undo(self):
        if self.history:
            self.doc["boxes"] = json.loads(self.history.pop())
            self.change()
            self.advance()

    def hold(self):
        if messagebox.askyesno("Hold","Set this frame aside for another review?"):
            self.doc.update(notes="Needs another full-frame review",status="hold",reviewer="")
            self.persist()
            self.load(self.i+1)

    def confirm(self):
        if not self.doc["boxes"] or any(b["label"]=="Unsure" or not b.get("class_reviewer") for b in self.doc["boxes"]):
            self.advance()
            return messagebox.showwarning("Incomplete","Check all boxes or hold this frame.")
        self.full()
        if messagebox.askyesno("Full frame check",
                f"{REVIEWER}, checked every road, parked vehicles, visible edges, tags and all unresolved cases?"):
            self.doc.update(status="reviewed",reviewer=REVIEWER,notes="")
            self.persist()
            self.load(self.i+1)


if __name__ == "__main__":
    root = tk.Tk()
    Pilot(root)
    root.mainloop()
