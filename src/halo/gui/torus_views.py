"""Native linked views, sharing one six-state trajectory and one time in units of T."""
import numpy as np
from PySide6 import QtCore as C, QtGui as G, QtWidgets as W
from pyqtgraph.functions import arrayToQPolygonF
from ..constants import DAY

TAU = 2*np.pi
NAMES = ("x", "y", "z", "ẋ", "ẏ", "ż")
ICE, GOLD, DIM = "#55f6d7", "#ffbf69", "#9bb8d1"


def donut(a, b):
    a, b = np.broadcast_arrays(a, b)
    r = 1 + .39*np.cos(b)
    return np.stack([r*np.cos(a), r*np.sin(a), .39*np.sin(b)], axis=-1)


def pen(colour, width=1., dashed=False):
    p = G.QPen(G.QColor(colour), width)
    if dashed:
        p.setDashPattern([5/width, 4/width])
    p.setCapStyle(C.Qt.RoundCap)
    return p


def line(p, xy, colour, width=1., dashed=False):
    if len(xy) >= 2:
        p.setPen(pen(colour, width, dashed))
        p.drawPolyline(arrayToQPolygonF(xy[:, 0], xy[:, 1]))


def dot(p, xy, colour, radius):
    p.setPen(C.Qt.NoPen)
    p.setBrush(G.QColor(colour))
    p.drawEllipse(C.QPointF(*xy), radius, radius)


def combo(items, handler):
    w = W.QComboBox()
    w.addItems(items)
    w.currentIndexChanged.connect(handler)
    return w


def button(name, handler):
    w = W.QPushButton(name)
    w.clicked.connect(handler)
    return w


class Panel(W.QWidget):
    def __init__(self, lab, title):
        super().__init__()
        self.lab = lab
        layout = W.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.box = W.QFrame()
        self.box.setStyleSheet("QFrame#torusTop{background:#102b44;border-top-left-radius:8px;border-top-right-radius:8px;}"
                               "QLabel{color:#e8f6ff;font-size:12px;font-weight:600;}"
                               "QComboBox,QPushButton{font-size:11px;padding:2px 4px;min-height:17px;min-width:0;}")
        self.box.setObjectName("torusTop")
        self.bar = W.QHBoxLayout(self.box)
        self.bar.setContentsMargins(8, 4, 5, 4)
        self.bar.setSpacing(3)
        self.title = W.QLabel(title)
        self.bar.addWidget(self.title)
        self.bar.addStretch()
        layout.addWidget(self.box)
        self.canvas = Canvas(self)
        layout.addWidget(self.canvas, 1)


class Canvas(W.QWidget):
    def __init__(self, panel):
        super().__init__()
        self.panel = panel
        self.setMinimumSize(160, 108)

    def paintEvent(self, event):
        p = G.QPainter(self)
        try:
            p.fillRect(self.rect(), G.QColor("#081d33"))
            p.setRenderHint(G.QPainter.Antialiasing)
            f = p.font()
            f.setPixelSize(11)
            p.setFont(f)
            if self.panel.lab.result is not None:
                self.panel.paint(p, self.width(), self.height())
            else:
                p.setPen(G.QColor(DIM))
                p.drawText(self.rect(), C.Qt.AlignCenter, "Select an orbit and find a torus")
        finally:
            p.end()

    def mousePressEvent(self, e):
        self.panel.press(e.position())

    def mouseMoveEvent(self, e):
        if e.buttons() & C.Qt.LeftButton and isinstance(self.panel, Projection):
            self.panel.rotate(e.position())

    def mouseDoubleClickEvent(self, e):
        if isinstance(self.panel, Projection):
            self.panel.reset()


class Projection(Panel):
    def __init__(self, lab, kind):
        self.kind = kind
        super().__init__(lab, ["Configuration", "Phase space", "Canonical torus"][kind])
        self.canvas.setCursor(C.Qt.OpenHandCursor)
        self.start = None
        self.canvas.setToolTip("Drag to rotate · Double-click to reset")
        self.axes = [0, 1, 2]
        self.custom_axes = False
        self.initial = [(-.52, .32), (-.88, .47), (-1.08, .59)][kind]
        self.reset()
        if kind == 0:
            self.camera = combo(["3D", "XY", "XZ", "YZ"], self.preset)
            self.camera.activated.connect(self.preset)
            self.bar.addWidget(self.camera)
        elif kind == 1:
            self.boxes = []
            for i in range(3):
                w = combo(NAMES, lambda k, j=i: self.axis_changed(j, k))
                w.setToolTip("Rotating-frame coordinate · each axis is scaled independently")
                self.boxes.append(w)
                self.bar.addWidget(w)
        self.bar.addWidget(button("Reset", self.reset))

    def preset(self, index):
        if index >= 0:
            self.a, self.b = [self.initial, (-np.pi/2, np.pi/2), (-np.pi/2, 0.), (0., 0.)][index]
            self.canvas.update()

    def reset(self):
        self.a, self.b = self.initial
        if hasattr(self, "camera"):
            self.camera.setCurrentIndex(0)
        self.canvas.update()

    def press(self, pos):
        self.start = pos, self.a, self.b

    def rotate(self, pos):
        if self.start is None:
            return
        start, a, b = self.start
        self.a, self.b = a-(pos.x()-start.x())*.01, b+(pos.y()-start.y())*.01
        if self.kind == 0:
            with C.QSignalBlocker(self.camera):
                self.camera.setCurrentIndex(0)
        self.canvas.update()

    def axis_changed(self, j, k):
        self.custom_axes = True
        if k in self.axes:
            self.axes[self.axes.index(k)] = self.axes[j]
        self.axes[j] = k
        self.set_axes(self.axes)

    def set_axes(self, axes):
        self.axes = list(axes)
        for w, k in zip(self.boxes, self.axes):
            with C.QSignalBlocker(w):
                w.setCurrentIndex(k)
        if self.lab.result is not None:
            self.prepare()

    def convert(self, x, time):
        if self.kind == 2:
            return donut(TAU*time, self.lab.rho*time)
        return (x[..., self.axes]-self.centre)/self.scale

    def prepare(self):
        lab = self.lab
        self.cache = None
        if self.kind == 2:
            t = np.linspace(0, TAU, 97)
            self.grid = [donut(t, b) for b in np.arange(16)*TAU/16]
            self.grid += [donut(a, t) for a in np.arange(28)*TAU/28]
        else:
            s = lab.result["mesh6"][..., self.axes]
            self.centre = (s.max((0,1))+s.min((0,1)))/2
            self.scale = np.ptp(s, axis=(0,1))/2 if self.kind else np.ones(3)
            self.scale[self.scale < 1e-11] = 1.
            u = (s-self.centre)/self.scale
            self.grid = [np.vstack((q, q[0])) for q in u[::max(1,len(u)//20)]]
            self.grid += [q for q in u.swapaxes(0,1)[::3]]
        self.path = self.convert(lab.path, np.arange(len(lab.path))/lab.steps)
        self.parent = self.convert(lab.parent, 0.) if self.kind == 0 else None
        self.radius = max(np.linalg.norm(np.vstack(self.grid), axis=1).max(), 1e-12)
        self.canvas.update()

    def paint(self, p, w, h):
        lab = self.lab
        key = (w, h, self.a, self.b)
        if key != self.cache:
            ca, sa, cb, sb = np.cos(self.a), np.sin(self.a), np.cos(self.b), np.sin(self.b)
            base = np.array([[-sa, ca, 0], [sb*ca, sb*sa, -cb]]).T
            extent = np.max(np.abs(np.vstack(self.grid) @ base), axis=0)
            scale = min(.43*w/max(extent[0],1e-12), .45*(h-21)/max(extent[1],1e-12), .85*min(w,h)/self.radius)
            self.mat = scale*base
            self.offset = np.array([w/2, (h-18)/2])
            self.points = self.path @ self.mat + self.offset
            self.mesh = [q @ self.mat+self.offset for q in self.grid]
            self.cache = key
        if lab.wire.isChecked():
            for xy in self.mesh:
                line(p, xy, "#3286abc9", .9)
        if self.parent is not None and lab.reference.isChecked():
            line(p, self.parent @ self.mat+self.offset, "#dc95eb", 1.5)
        head = self.convert(lab.state, lab.t) @ self.mat+self.offset
        hi = int(lab.t*lab.steps)
        lo = max(0, hi-lab.steps)
        if lab.history.isChecked() and lo:
            cut = max(0, lo-3*lab.steps)
            line(p, self.points[:cut+1], "#52619cef", 1.1, True)
            line(p, self.points[cut:lo+1], "#8bbfff", 1.55, True)
        recent = np.vstack([self.points[lo:hi+1], head])
        line(p, recent, "#dd04182d", 5)
        line(p, recent, ICE, 2.6)
        if lab.marks.isChecked() and lab.index:
            hits = lab.samples[:lab.index]
            xy = self.convert(hits[:,1:],hits[:,0]) @ self.mat+self.offset
            for point in xy:
                dot(p, point, GOLD, 2.35)
            dot(p, xy[-1], GOLD, 4)
        dot(p, head, "#05213b", 6)
        dot(p, head, "white", 4)
        if self.kind == 2:
            angles = np.degrees([TAU*lab.t, lab.rho*lab.t]) % 360
            text = "θ₁  %.1f°     θ₂  %.1f°" % tuple(angles.round(1) % 360)
        else:
            centre = np.array([29,h-42])
            for j, colour in enumerate(("#7ef7e0","#9dbeff","#eaadd2")):
                v = self.mat[j]/np.linalg.norm(self.mat[:,0])
                if np.linalg.norm(v) < .08:
                    continue
                line(p, np.array([centre,centre+v*15]), colour, 1.4)
                p.setPen(G.QColor(colour))
                p.drawText(C.QPointF(*(centre+v*21+[-3,4])), NAMES[self.axes[j]])
            text = "    ".join(f"{NAMES[j]} {lab.state[j]:.5g}" for j in self.axes)
        p.setPen(G.QColor(ICE))
        p.drawText(0,h-19,w,18,C.Qt.AlignCenter,text)


class Section(Panel):
    def __init__(self, lab):
        super().__init__(lab, "Poincaré section")
        self.mode = combo(["Every T", "y = 0 ↑", "Local y ↑"], lab.sample_mode)
        self.mode.setToolTip("Fixed times kT, or upward crossings of zero or the mean y of the initial circle")
        self.prev = button("‹", lambda: lab.visit(-1))
        self.next = button("›", lambda: lab.visit(1))
        for w in (self.mode, self.prev, self.next):
            self.bar.addWidget(w)
        self.canvas.setCursor(C.Qt.CrossCursor)
        self.canvas.setToolTip("Click any sample to jump to its time. Dim points are future samples.")
        self.xy = None

    def prepare(self):
        self.xy = None
        self.linear = self.circle = None
        s = self.lab.samples[:,1:]
        if not len(s):
            return
        if self.mode.currentIndex() == 0:
            r = self.lab.result
            self.circle = r["circle"].evaluate(np.linspace(0, TAU, 201))
            self.linear = np.vstack([r["linear"],r["linear"][0]])
            self.axes = sorted(np.argsort(np.ptp(self.circle[:,:3], axis=0))[-2:])
            if np.ptp(self.circle[:,self.axes],axis=0).min() < 1e-11:
                self.axes = sorted(np.argsort(np.ptp(self.circle, axis=0))[-2:])
            s = np.vstack([s,self.circle,self.linear])
        else:
            self.axes = [0,2] if np.ptp(s[:,2]) > 1e-10 else [0,3]
            if np.ptp(s[:,self.axes],axis=0).min() < 1e-11:
                self.axes = sorted(np.argsort(np.ptp(s,axis=0))[-2:])
        a = s[:,self.axes]
        self.lo, self.hi = a.min(0), a.max(0)

    def project(self, s):
        return (s[:,self.axes]-self.lo)*self.scale+self.origin

    def paint(self, p, w, h):
        lab = self.lab
        p.setPen(G.QColor(DIM))
        if not len(lab.samples):
            p.drawText(self.canvas.rect(), C.Qt.AlignCenter, "No upward crossings here.\nTry Local y or Every T.")
            return
        self.scale = np.array([w-96, 55-h])/np.maximum(self.hi-self.lo,1e-14)
        self.origin = np.array([68,h-35])
        self.xy = self.project(lab.samples[:,1:])
        for f in (0.,.5,1.):
            x,y = self.lo+f*(self.hi-self.lo)
            u,v = self.origin+np.array([w-96,55-h])*f
            p.setPen(pen("#23435c"))
            p.drawLine(C.QPointF(u,15), C.QPointF(u,h-28))
            p.drawLine(C.QPointF(60,v), C.QPointF(w-16,v))
            p.setPen(G.QColor(DIM))
            p.drawText(int(u)-34,h-28,68,14,C.Qt.AlignCenter,f"{x:.5g}")
            p.drawText(0,int(v)-8,56,16,C.Qt.AlignRight|C.Qt.AlignVCenter,f"{y:.5g}")
        if self.circle is not None:
            line(p,self.project(self.linear),"#b39bdf",1.2,True)
            line(p,self.project(self.circle),"#38cdbb",1.3)
        for point in self.xy:
            dot(p,point,"#476581",2.7)
        for point in self.xy[:lab.index]:
            dot(p,point,GOLD,3.)
        if lab.index:
            dot(p,self.xy[lab.index-1], "white" if lab.at_sample else GOLD,5)
        i,j = self.axes
        p.setPen(G.QColor(DIM))
        t = f"   ·   {lab.samples[lab.index-1,0]:.4f} T" if lab.index else ""
        p.drawText(0,h-15,w,14,C.Qt.AlignCenter,
                   f"{NAMES[i]}  ×  {NAMES[j]}     {lab.index} / {len(self.xy)}{t}")

    def press(self, pos):
        if self.xy is not None:
            dist = np.linalg.norm(self.xy-[pos.x(),pos.y()],axis=1)
            if dist.min() < 15:
                self.lab.jump(self.lab.samples[dist.argmin(),0])


class TorusLab(W.QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumSize(670, 410)
        self.result = None
        self.t = 0.
        self.panels = [Projection(self,i) for i in range(3)]
        self.cut = Section(self)
        grid = W.QGridLayout(self)
        grid.setContentsMargins(0,0,0,0)
        grid.setSpacing(5)
        for i,panel in enumerate(self.panels+[self.cut]):
            grid.addWidget(panel,i//2,i%2)
        for i in range(2):
            grid.setColumnStretch(i,1)
            grid.setRowStretch(i,1)
        self.play = W.QPushButton("▶ Play")
        self.play.setCheckable(True)
        self.play.toggled.connect(self.toggle)
        self.slider = W.QSlider(C.Qt.Horizontal)
        self.slider.valueChanged.connect(lambda v:self.jump(v/self.steps))
        self.speed = combo(["0.1 T/s","0.5 T/s","1 T/s","4 T/s"],lambda:None)
        self.speed.setCurrentIndex(1)
        self.label = W.QLabel()
        self.label.setMinimumWidth(122)
        bar = W.QHBoxLayout()
        for w in (self.play,button("↺",lambda:self.jump(0)),button("− T",lambda:self.jump(self.t-1)),
                  button("+ T",lambda:self.jump(self.t+1)),self.slider,self.speed,self.label):
            bar.addWidget(w,1 if w is self.slider else 0)
        grid.addLayout(bar,2,0,1,2)
        row = W.QHBoxLayout()
        self.wire,self.history,self.marks,self.reference = [W.QCheckBox(s) for s in
            ("Mesh","Dashed trail","Samples","Parent orbit")]
        for w in (self.wire,self.history,self.marks,self.reference):
            w.setChecked(True)
            w.toggled.connect(self.repaint_plots)
            row.addWidget(w)
        row.addStretch()
        row.addWidget(W.QLabel('<span style="color:#32cdb6">━━ Last T</span>   <span style="color:#78aaf0">┄┄ Earlier</span>'))
        grid.addLayout(row,3,0,1,2)
        self.setStyleSheet("QPushButton, QComboBox { min-width:0; padding:3px 6px; font-size:12px; } QCheckBox {font-size:11px; spacing:3px;}")
        self.timer = C.QTimer(self)
        self.timer.setInterval(33)
        self.clock = C.QElapsedTimer()
        self.timer.timeout.connect(self.tick)
        self.clear()

    def clear(self):
        self.play.setChecked(False)
        self.result = self.cut.xy = None
        self.label.clear()
        self.setEnabled(False)
        for panel in self.panels:
            panel.cache = panel.mesh = panel.points = panel.path = panel.grid = None
        self.repaint_plots()

    def load(self,r):
        self.play.setChecked(False)
        self.result = r
        self.rho = r["circle"].rho
        self.days = r["circle"].T*r["orbit"].model.tstar/DAY
        self.limit,self.steps = r["track6"].shape[:2]
        self.path = np.vstack([r["track6"].reshape(-1,6),r["crossings"][-1]])
        self.parent = r["orbit"].states(401).x[:,:3]
        with C.QSignalBlocker(self.slider):
            self.slider.setRange(0,self.limit*self.steps)
            self.slider.setPageStep(self.steps)
        self.setEnabled(True)
        self.t = min(6., self.limit)
        for panel in self.panels:
            panel.prepare()
        if not self.panels[1].custom_axes:
            self.panels[1].set_axes([0,1,3] if np.ptp(self.path[:,5]) < 1e-10 else [0,3,5])
        self.cut.mode.setItemData(2,f"y = {r['plane_y']:.8g}, ẏ > 0",C.Qt.ToolTipRole)
        self.sample_mode()

    def sample_mode(self):
        if self.result is None:
            return
        self.play.setChecked(False)
        r=self.result
        self.samples = (np.column_stack((np.arange(self.limit+1),r["crossings"])),
                        r["plane_hits"],r["local_hits"])[self.cut.mode.currentIndex()]
        self.cut.prepare()
        self.seek(self.t)

    def visit(self,delta):
        i = self.index if delta>0 else self.index-1-int(self.at_sample)
        if 0<=i<len(self.samples):
            self.jump(self.samples[i,0])

    def jump(self,t):
        self.play.setChecked(False)
        self.seek(t)

    def seek(self,t):
        if self.result is None:
            return
        self.t = float(np.clip(t,0,self.limit))
        self.index = int(np.searchsorted(self.samples[:,0],self.t+1e-10,side="right"))
        self.at_sample = bool(self.index and abs(self.t-self.samples[self.index-1,0])<1e-10)
        self.cut.next.setEnabled(self.index<len(self.samples))
        self.cut.prev.setEnabled(self.index>int(self.at_sample))
        u = self.t*self.steps
        i = int(u)
        if self.at_sample:
            self.state = self.samples[self.index-1,1:]
        else:
            self.state = self.path[i]+(u-i)*(self.path[min(i+1,len(self.path)-1)]-self.path[i])
        with C.QSignalBlocker(self.slider):
            self.slider.setValue(round(u))
        self.label.setText(f"{self.t:.3f} T  ·  {self.t*self.days:.2f} d")
        self.repaint_plots()

    def repaint_plots(self):
        for panel in self.panels+[self.cut]:
            panel.canvas.update()

    def toggle(self,on):
        self.play.setText("Ⅱ Pause" if on else "▶ Play")
        if on:
            if self.t>=self.limit:
                self.seek(0)
            self.clock.start()
            self.timer.start()
        else:
            self.timer.stop()

    def tick(self):
        speed=(.1,.5,1.,4.)[self.speed.currentIndex()]
        self.seek(self.t+min(self.clock.restart(),150)*speed/1000)
        if self.t>=self.limit:
            self.play.setChecked(False)
