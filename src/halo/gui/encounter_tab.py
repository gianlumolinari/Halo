"""Linked views of the actual moon tours alongside the design tools."""
import numpy as np
import pyqtgraph as pg
from PySide6 import QtWidgets as W, QtCore
from .. import encounters as E, tours
from .common import _button
from .views import Table, plot2d, pen
from .theme import FlowLayout

BLUE, GOLD, AQUA = (80,156,246), (247,168,58), (26,184,159)
DAY = 86400


def fmt(v):
    return f"{v:,.3f}" if np.isfinite(v) else "—"


class EncounterTab(W.QWidget):
    def __init__(self, page):
        super().__init__()
        self.page = page
        root = W.QVBoxLayout(self)
        root.setContentsMargins(8, 6, 8, 4)
        bar = W.QWidget()
        flow = FlowLayout(bar, margin=0, hspacing=7, vspacing=4)
        root.addWidget(bar)
        self.source = W.QComboBox()
        self.source.addItem("JUICE · CReMA 5.2 / SPICE", "crema")
        for key, name in E.MISSIONS.items():
            self.source.addItem(name+" · timeline", key)
        self.offset = W.QComboBox()
        for h in (12,24,48):
            self.offset.addItem(f"+{h} h", h)
        self.offset.setCurrentIndex(1)
        self.offset.setToolTip("Epoch for the planet-centred osculating orbit after closest approach")
        self.mode = W.QComboBox()
        self.mode.addItems(["Tisserand graph","Period comparison","B-plane","Pump and crank","Resonance tree"])
        self.floor = W.QSpinBox()
        self.floor.setRange(0,50000)
        self.floor.setValue(100)
        self.floor.setSuffix(" km")
        self.floor.setPrefix("Min. ")
        self.floor.setToolTip("Minimum flyby altitude for the resonance tree and turn envelope")
        self.jump = _button("View in Missions")
        self.seed = _button("Design from flyby", primary=True)
        self.save = _button("CSV…")
        for widget in (self.source,self.mode,self.offset,self.floor,self.jump,self.seed,self.save):
            flow.addWidget(widget)
        self.info, self.notes = W.QLabel(), W.QLabel()
        for label in (self.info,self.notes):
            label.setWordWrap(True)
        root.addWidget(self.info)
        self.split = W.QSplitter(QtCore.Qt.Vertical)
        self.chart = plot2d()
        self.tree = W.QTreeWidget()
        self.tree.setHeaderLabels(["Return • expand for next hop","Period [d]","Leg [d]","Periapsis [R]","Apoapsis [R]"])
        self.tree.setColumnWidth(0,215)
        self.stack = W.QStackedWidget()
        self.stack.addWidget(self.chart)
        self.stack.addWidget(self.tree)
        self.split.addWidget(self.stack)
        self.grid = Table(["UTC","Moon","Next leg","Alt [km]","v∞ [km/s]","Turn [°]","Patched [d]",
                           "Reference [d]","ΔT [%]","B·T [km]","B·R [km]","Pump in [°]","Out [°]",
                           "Crank in [°]","Out [°]","In x","In y","In z","Out x","Out y","Out z"])
        self.split.addWidget(self.grid)
        self.split.setSizes([450,180])
        root.addWidget(self.split,1)
        root.addWidget(self.notes)
        self.grid.currentCellChanged.connect(self.select)
        self.source.currentIndexChanged.connect(lambda: self.reload(0))
        self.offset.currentIndexChanged.connect(lambda: self.reload(self.grid.currentRow()))
        self.mode.currentIndexChanged.connect(self.draw)
        self.floor.valueChanged.connect(self.draw)
        self.jump.clicked.connect(self.back)
        self.seed.clicked.connect(self.design)
        self.save.clicked.connect(lambda: self.grid.export_csv())
        self.tree.itemDoubleClicked.connect(self.choose_return)
        self.reload(1)

    def load_mission(self,key,event=None):
        with QtCore.QSignalBlocker(self.source):
            self.source.setCurrentIndex(self.source.findData("crema" if key=="juice" and event is None else key))
        self.reload(event if event is not None else 0)

    def reload(self,index):
        self.system,self.phase,self.rows = E.extract(self.source.currentData(),self.offset.currentData())
        with QtCore.QSignalBlocker(self.grid):
            self.grid.fill([[q["utc"],q["moon"].title(),q["leg"],*map(fmt,(
                q["altitude"],q["vinf"],q["turn"],q["period_patched"]/DAY,q["period_spk"]/DAY,
                q["residual"],q["BT"],q["BR"],q["pump_in"],q["pump_out"],q["crank_in"],q["crank_out"],
                *q.get("asym_in",[np.nan]*3),*q.get("asym_out",[np.nan]*3)))] for q in self.rows])
        self.grid.selectRow(max(0,min(index,len(self.rows)-1)))
        self.select()

    def select(self,*_):
        i = self.grid.currentRow()
        if i >= 0:
            self.i = i
            self.draw()

    def back(self):
        p = self.page.win.page["MissionsPage"]
        self.page.win.show_page(p)
        key = self.source.currentData()
        p.show_mission("juice" if key=="crema" else key, self.phase.central_body)
        p.anim.stop()
        p.anim.set_frame(int(np.argmin(abs(p.phase.ets-self.rows[self.i]["et"]))))
        if "event" in self.rows[self.i]:
            p.events.selectRow(self.rows[self.i]["event"])

    def choose_return(self,item,col):
        self.design(target=item.data(0,QtCore.Qt.UserRole))

    def design(self,checked=False,target=None):
        p,q = self.page,self.rows[self.i]
        if not np.isfinite(q["vinf"]):
            return
        m = self.system[q["moon"]]
        p.planet.setCurrentText(self.system.planet.title())
        p.moon.setCurrentText(q["moon"].title())
        p.method.setCurrentText("Resonance hopping")
        p.vinf.setValue(q["vinf"])
        p.alt_min.setValue(self.floor.value())
        start = tours.vinf_to_orbit(m,p.vinf.value(),np.radians(q["pump_in"]))["period"]
        if not np.isfinite(start):
            p.method.setCurrentText("Planet capture with flyby")
        else:
            p.p_start.setValue(start/DAY)
        p.p_target.setValue((target or m.period)/DAY)
        p.tabs.setCurrentWidget(p.graph)
        p.note("Flyby inputs loaded. Check the circular model and target, then compute the tour.")

    def dots(self,x,y):
        mask = np.isfinite(x)&np.isfinite(y)
        scatter = pg.ScatterPlotItem(x[mask],y[mask],data=np.flatnonzero(mask),size=10,
                                     pen=None,brush=pg.mkBrush(*BLUE),hoverable=True,hoverSize=15,
                                     tip=lambda x,y,data: self.rows[data]["utc"]+"  "+self.rows[data]["moon"])
        scatter.sigClicked.connect(lambda _,pts: self.grid.selectRow(int(pts[0].data())) if pts else None)
        self.chart.addItem(scatter)
        if mask[self.i]:
            self.chart.plot([x[self.i]],[y[self.i]],pen=None,symbol="o",symbolSize=17,
                            symbolBrush=GOLD,symbolPen=pen((255,255,255),1.5))

    def draw(self,*_):
        if not hasattr(self,"i"):
            return
        q = self.rows[self.i]
        mode = self.mode.currentIndex()
        valid = np.isfinite(q["vinf"])
        self.seed.setEnabled(bool(valid))
        self.floor.setVisible(mode in (3,4))
        self.stack.setCurrentIndex(int(mode==4))
        p = self.chart
        p.clear()
        p.setAspectLocked(mode==2)
        p.enableAutoRange()
        m = self.system[q["moon"]]
        spk = self.source.currentData()=="crema"
        base = ("ESA CReMA 5.2 · planned, 35 hyperbolic passes ≤60,000 km · ECLIPJ2000" if spk else
                self.phase.title+" · approximate from sampled states · "+self.phase.frame_label)
        self.info.setText(f"<b>{q['moon'].title()} &nbsp; {q['utc']}</b> &nbsp; {self.i+1}/{len(self.rows)}"
                          f" &nbsp; {q['altitude']:,.0f} km &nbsp; v∞ {fmt(q['vinf'])} km/s &nbsp; Next leg {q['leg']}")
        note = ""
        if mode==0:
            R = self.system.radius
            x,y = [np.array([r[k]/R for r in self.rows]) for k in ("ra","rp")]
            if valid:
                curve = tours.tisserand_graph(self.system,[q["vinf"]],[m.name],n=721)[m.name][0]
                ok = (curve["rp"]>=R)&(curve["ra"]<np.nanmax(x)*R*1.15)
                p.plot(np.where(ok,curve["ra"]/R,np.nan),curve["rp"]/R,connect="finite",pen=pen(AQUA,2))
            p.plot(x,y,connect="finite",pen=pen((115,134,159),1))
            self.dots(x,y)
            labels = ("Reference tour • select a pass","Apoapsis [planet radii]","Periapsis [planet radii]")
            note = "Teal shows the selected moon’s coplanar constant-v∞ curve. Points use osculating orbits."
        elif mode==1:
            x = np.arange(1,len(self.rows)+1)
            y = np.array([r["residual"] for r in self.rows])
            p.addItem(pg.InfiniteLine(0,angle=0,pen=pen(AQUA,1)))
            self.dots(x,y)
            labels = ("Patched vs reference period","Encounter","100 × (T patched / T reference − 1) [%]")
            note = "Dashes indicate unavailable or unbound periods. Resonance labels are timing estimates."
        elif mode==2:
            labels = ("Incoming B-plane","B·T [km]","B·R [km]")
            if valid:
                t=np.linspace(0,2*np.pi,200)
                for a,col in ((m.radius,BLUE),(m.radius*np.sqrt(1+2*m.gm/(m.radius*q["vinf"]**2)),AQUA)):
                    p.plot(a*np.cos(t),a*np.sin(t),pen=pen(col,1.5))
                p.plot([0,q["BT"]],[0,q["BR"]],pen=pen(GOLD,2),symbol="o",symbolBrush=GOLD)
            note = "Blue is the moon radius, teal the focused impact limit. T ∥ S × orbit normal, R = S × T. Asymptotes in km/s."
        elif mode==3:
            labels = ("Incoming to outgoing excess velocity","Pump [°]","Crank [°]")
            if valid:
                a,b = np.radians([q["pump_in"],q["crank_in"]])
                limit=tours.max_turn(m,q["vinf"],self.floor.value())
                u=np.linspace(0,180,181)
                v=np.linspace(-180,180,241)
                ia,ib=np.where(np.cos(a)*np.cos(np.radians(u[:,None]))+
                    np.sin(a)*np.sin(np.radians(u[:,None]))*np.cos(b-np.radians(v[None,:])) >= np.cos(limit))
                p.plot(u[ia],v[ib],pen=None,symbol="s",symbolSize=3,symbolBrush=(*AQUA,90),symbolPen=None)
                for tag,col in (("in",BLUE),("out",GOLD)):
                    p.plot([q["pump_"+tag]],[q["crank_"+tag]],pen=None,symbol="o",symbolBrush=col,symbolSize=13)
            note = "Blue is incoming, gold outgoing. Teal marks directions allowed by the minimum altitude."
        else:
            self.tree.clear()
            def insert(parent,r):
                item=W.QTreeWidgetItem(parent,[f"{r['n']}:{r['m']}",fmt(r["period"]/DAY),fmt(r["time"]/DAY),
                                                fmt(r["rp"]/self.system.radius),fmt(r["ra"]/self.system.radius)])
                item.setData(0,QtCore.Qt.UserRole,r["period"])
                return item
            for r,children in E.reachable(self.system,q,self.floor.value()):
                root=insert(self.tree,r)
                for child in children:
                    insert(root,child)
            note = (f"{self.tree.topLevelItemCount()} first hops at fixed incoming crank. Double-click a target to seed the "
                    "planar minimum-time solver. The solver chooses its own chain.")
        if mode!=4:
            p.setTitle(labels[0])
            p.setLabel("bottom",labels[1])
            p.setLabel("left",labels[2])
        if not valid:
            note="No hyperbolic excess at this pass. Flyby geometry is unavailable."
        self.notes.setText(base+"\n"+note)
