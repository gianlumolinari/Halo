"""Shared quantitative scale and member selection for all periodic-orbit views."""
import numpy as np
import pyqtgraph as pg
from PySide6 import QtWidgets as W, QtCore
from .common import _button, _group, _spin, _ispin
from .theme import FlowLayout
from .views import pen

FIELDS = ["Jacobi constant", "Member", "Period [d]", "log₁₀ stability", "Primary altitude [km]",
          "Secondary altitude [km]", "Max |z| [km]", "Initial speed [km/s]", "x₀ [LU]", "y₀ [LU]",
          "z₀ [LU]", "ẋ₀ [VU]", "ẏ₀ [VU]", "ż₀ [VU]"]


def columns(fam, samples):
    m = fam.model
    alts = np.array([m.min_altitudes_km(o["X"]) for o in samples])
    z = np.array([np.max(abs(o["X"][:,2])) for o in samples])*m.lstar
    x = np.asarray([o.x0 for o in fam.orbits])
    return np.column_stack([fam.jacobi,np.arange(len(fam)),fam.period*m.tstar/86400,
                            np.log10(np.maximum(fam.stability,1)),alts,z,
                            np.linalg.norm(x[:,3:],axis=1)*m.vstar,x])


def combo(items, initial=0):
    cb = W.QComboBox()
    cb.addItems(items)
    cb.setCurrentIndex(initial)
    return cb


class FamilyTools:
    def setup_scale(self):
        self.colour_field = combo(FIELDS)
        self.palette_choice = combo(["Viridis","Plasma","Turbo","Cividis","Magma"])
        self.density = _ispin(120,2,400,10)
        self.opacity = _spin(.88,.05,1.,.05,2)
        self.stroke = _spin(1.25,.5,5,.25,2)
        self.scale_readout = W.QLabel()
        self.scale_readout.setWordWrap(True)
        self.ramp = W.QFrame()
        self.ramp.setFixedHeight(8)
        self.form.addWidget(_group("Family appearance",[("Colour by",self.colour_field),("Palette",self.palette_choice),
                  self.ramp,self.scale_readout,("Orbits drawn",self.density),("Opacity",self.opacity),("Line width",self.stroke)]))
        for cb in (self.colour_field,self.palette_choice):
            cb.currentIndexChanged.connect(self.restyle)
        for sb in (self.density,self.opacity,self.stroke):
            sb.valueChanged.connect(self.restyle)

    def setup_axes(self,layout):
        bar = W.QWidget()
        flow = FlowLayout(bar,margin=0,hspacing=6,vspacing=4)
        self.fam_x,self.fam_y = combo(FIELDS),combo(FIELDS,2)
        for cb in (self.fam_x,self.fam_y):
            cb.currentIndexChanged.connect(self.draw_family)
        copy = _button("Copy state")
        copy.clicked.connect(self.copy_state)
        save = _button("Export orbit…")
        save.clicked.connect(self.save_orbit)
        figure = _button("Print figure…")
        figure.clicked.connect(self.print_family)
        for widget in (W.QLabel("X"),self.fam_x,W.QLabel("Y"),self.fam_y,self.pin_btn,self.halo_n,self.halo_s,copy,save,figure):
            flow.addWidget(widget)
        layout.addWidget(bar)

    def copy_state(self):
        if self._po:
            W.QApplication.clipboard().setText(" ".join(f"{v:.17g}" for v in self._po.x0))
            self.note("Copied barycentric rotating state in LU and VU.")

    def save_orbit(self):
        if not self._po:
            return
        from pathlib import Path
        path,_ = W.QFileDialog.getSaveFileName(self,"Export rotating orbit","orbit.csv",
                                               "CSV (*.csv);;MATLAB (*.m);;Python (*.py)")
        if not path:
            return
        po = self._po
        sol = po.states(1200)
        ext = Path(path).suffix
        text = f"mu = {po.model.mu:.17g};\nT = {po.period:.17g};\nC = {po.jacobi:.17g};\n"
        x = ", ".join(f"{v:.17g}" for v in po.x0)
        if ext==".py":
            Path(path).write_text("from halo.models import CR3BP\nfrom halo.cr3bp import PeriodicOrbit\n"+text+
                f"orbit = PeriodicOrbit(CR3BP(mu=mu,lstar={po.model.lstar!r},tstar={po.model.tstar!r},primaries={po.model.primaries!r}), [{x}], T)\nsol = orbit.states(1200)\n")
        elif ext==".m":
            from io import StringIO
            data=StringIO()
            np.savetxt(data,np.column_stack([sol.t,sol.x[:,:6]]))
            Path(path).write_text(text+f"x0 = [{x}];\n% t x y z vx vy vz, rotating DU and TU\nX = [\n"+data.getvalue()+"];\nplot3(X(:,2),X(:,3),X(:,4)); axis equal\n")
        else:
            np.savetxt(path,np.column_stack([sol.t,sol.x[:,:6]]),delimiter=",",header="t_TU,x_LU,y_LU,z_LU,vx_VU,vy_VU,vz_VU",comments="")

    def print_family(self):
        from .provenance import export_plot
        path,_ = W.QFileDialog.getSaveFileName(self,"Export on white","family.svg","SVG (*.svg);;PNG (*.png)")
        if path:
            export_plot(self.famplot,path,self,light=True)

    def arrange_family(self):
        fam = self.fam
        vals = self._data[:,self.colour_field.currentIndex()]
        lo,hi = vals.min(),vals.max()
        cm = pg.colormap.get(self.palette_choice.currentText().lower())
        t = (vals-lo)/(hi-lo) if hi>lo else np.full(len(vals),.5)
        self._colors = [tuple(map(int,c[:3])) for c in cm.map(.19+.81*t)]
        stops = ",".join(f"stop:{s:.3f} {cm.mapToQColor(.19+.81*s).name()}" for s in np.linspace(0,1,15))
        self.ramp.setStyleSheet(f"background:qlineargradient(x1:0,y1:0,x2:1,y2:0,{stops});border-radius:4px")
        pick = np.unique(np.r_[np.linspace(0,len(fam)-1,min(len(fam),self.density.value())).round().astype(int),
                                 vals.argmin(),vals.argmax(),[int(b[0]) for b in fam.bifurcations]]).astype(int)
        self._anim_members = list(pick)
        self._fam_curves = [self._samples[i]["X"][:,:3] for i in pick]
        self._fam_C = self._data[pick,0]
        self._scale = [(self._colors[i],f"{self.colour_field.currentText()} {vals[i]:.9g}") for i in (vals.argmin(),vals.argmax())]
        self.scale_readout.setText(f"{lo:.10g}  →  {hi:.10g}    •    {len(pick)} of {len(fam)}")
        self.scale_readout.setToolTip("Altitude and amplitude use sampled states. Extrema and bifurcation neighbours are retained.")
        return [dict(self._samples[i],rgb=self._colors[i],scale=self._scale) for i in pick]

    def restyle(self,*_):
        if self.fam is None:
            return
        mode = self.player.mode.currentIndex()
        members=self.arrange_family()
        self.draw_family()
        self.player.set_family(members,show=mode==1)
        self.show_orbit()

    def mark_index(self,i):
        if self.fam is not None and getattr(self,"_fam_sel",None) is not None and 0<=i<len(self._data):
            self._fam_sel.setData([self._data[i,self.fam_x.currentIndex()]],[self._data[i,self.fam_y.currentIndex()]])

    def _mark_member(self,i):
        if self.fam is not None and i<len(self._anim_members):
            self.mark_index(self._anim_members[i])

    def draw_family(self,*_):
        if self.fam is None:
            return
        p = self.famplot
        p.clear()
        p.addLegend()
        p.getPlotItem().legend.clear()
        p.setTitle(f"{self.fam.name}  •  Colour by {self.colour_field.currentText()}  •  Select a point")
        p.setLabel("bottom",self.fam_x.currentText())
        p.setLabel("left",self.fam_y.currentText())
        x,y=self._data[:,self.fam_x.currentIndex()],self._data[:,self.fam_y.currentIndex()]
        p.plot(x,y,pen=pen((115,134,156),1))
        def tip(x,y,data):
            q=self._data[data]
            return f"Member {data}   C = {q[0]:.12g}\nPeriod {q[2]:.6g} d   ν = {10**q[3]:.5g}\nAltitudes {q[4]:,.1f} / {q[5]:,.1f} km"
        sp=pg.ScatterPlotItem(x,y,brush=[pg.mkBrush(*rgb) for rgb in self._colors],size=9,pen=None,
                              data=list(range(len(x))),hoverable=True,hoverSize=15,tip=tip)
        sp.sigClicked.connect(lambda _,pts: self.member.setValue(int(pts[0].data())) if pts else None)
        p.addItem(sp)
        for i,kind,j,orb in self.fam.bifurcations:
            p.plot([x[i]],[y[i]],pen=None,symbol="d",symbolSize=14,symbolBrush=(250,180,85),
                   name=f"{kind} • nearest sample")
        self._fam_sel=p.plot([],[],pen=None,symbol="o",symbolSize=18,symbolBrush=None,
                             symbolPen=pen((246,151,61),2.2))
        self.mark_index(self.member.value())
        p.enableAutoRange()

    def pick_top(self,event):
        if self.fam is None or self.tubes or event.button()!=QtCore.Qt.LeftButton:
            return
        vb=self.top.getViewBox()
        pos=vb.mapSceneToView(event.scenePos())
        unit=np.maximum(np.abs(vb.viewPixelSize()),1e-15)
        d=[np.min(np.linalg.norm((c[:,:2]-[pos.x(),pos.y()])/unit,axis=1)) for c in self._fam_curves]
        if d and min(d)<10:
            self.member.setValue(int(self._anim_members[np.argmin(d)]))
