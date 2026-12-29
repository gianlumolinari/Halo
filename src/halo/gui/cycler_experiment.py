"""Reproducible, dimensionless experiments for the cycler papers."""
import numpy as np
import pyqtgraph as pg
from PySide6 import QtWidgets as W, QtCore
from .. import cycler_study as study
from .common import _button, _spin, _ispin
from .theme import FlowLayout
from .views import Table, pen, plot2d

BLUE, GOLD, GREEN = (79,165,255),(252,169,74),(62,211,160)


class CyclerExperiment(W.QWidget):
    def __init__(self,page):
        super().__init__()
        self.page=page
        root=W.QVBoxLayout(self)
        top=W.QWidget()
        layout=FlowLayout(top,margin=0,hspacing=7,vspacing=4)
        root.addWidget(top)
        self.mode=W.QComboBox()
        self.mode.addItems(["Table I • 2026","Mass ratio","Return map","(2,1) window • 2025"])
        self.mu=_spin(.01215,1e-7,.5,1e-6,14)
        self.mu.setPrefix("Target μ   ")
        self.n=_ispin(16,2,120)
        self.n.setSuffix(" steps")
        self.span=_spin(.00001,1e-10,.01,1e-6,10)
        self.span.setPrefix("± Δx   ")
        self.go=_button("Compute",True)
        self.go.clicked.connect(self.run)
        self.status=W.QLabel()
        self.status.setWordWrap(True)
        self.status.setOpenExternalLinks(True)
        for w in (self.mode,self.mu,self.n,self.span,self.go):
            layout.addWidget(w)
        self.plot=plot2d()
        self.table=Table(["μ","Class","C","T [TU]","sₚ paper","sₚ Halo","sᵥ paper","sᵥ Halo","Half defect"])
        split=W.QSplitter(QtCore.Qt.Vertical)
        split.addWidget(self.plot)
        split.addWidget(self.table)
        split.setSizes([430,200])
        root.addWidget(split,1)
        root.addWidget(self.status)
        self.seeds=[study.printed(i) for i in range(len(study.cases))]
        self.table.fill([[f"{mu:.13g}",str(k),f"{c:.15g}",f"{t:.12g}",f"{sp:.4f}",f"{q.nu:.7f}",
                          f"{sv:.4f}",f"{q.nu_z:.7f}",f"{q.defect:.2e}"]
                         for (mu,k,x,c,t,sp,sv),q in zip(study.cases,self.seeds)])
        self.table.currentCellChanged.connect(self.reset)
        self.mode.currentIndexChanged.connect(self.reset)
        self.table.selectRow(1)

    def key(self):
        return self.mode.currentIndex(),self.table.currentRow(),self.mu.value(),self.n.value(),self.span.value()

    def axes(self,name,x,y,equal=False):
        p=self.plot
        p.clear()
        p.setAspectLocked(equal)
        p.setTitle(name)
        p.setLabel("bottom",x)
        p.setLabel("left",y)
        p.enableAutoRange()

    def reset(self,*_):
        k,i,*_=self.key()
        if i<0:
            return
        self.table.setVisible(k!=3)
        self.mu.setVisible(k==1)
        self.n.setVisible(k==1)
        self.span.setVisible(k==2)
        self.go.setVisible(k!=0)
        q=self.seeds[i]
        self.mu.setValue(q.model.mu*.99999)
        if k==3:
            self.axes("Earth–Moon (2,1) • AAS 25-621, Table 3","Far-side distance relative to ν ≈ 0 [m]","Planar index")
            self.status.setText("Compute to search from a Jacobi ladder seed, continue the family and locate the two planar boundaries.")
            return
        self.axes(f"μ = {q.model.mu:.12g}   •   {q.klass}   •   rotating frame","x [DU]","y [DU]",True)
        _,x=q.path()
        self.plot.plot(x[:,0],x[:,1],pen=pen(BLUE,1.8))
        self.plot.plot([-q.model.mu,1-q.model.mu],[0,0],pen=None,symbol="o",symbolBrush=GOLD,symbolSize=11)
        self.status.setText('<a href="https://doi.org/10.1103/6jy8-bls1">Ross &amp; Roberts-Tsoukkas (2026), Table I</a>'
            ' • Printed initial data, no correction. The residual is ‖(y, ẋ)‖ at T/2. '
            'Stability indices can be sensitive to printed precision. Select a row for local experiments.')

    def run(self):
        k,i,target,n,span=self.key()
        self.page.run("cycler_experiment",self.done,guard=self.key,action=["","track","returns","window"][k],
                      index=i,target=target,n=n,span=span)

    def done(self,r):
        k,i,target,n,span=self.key()
        if k==1:
            self.axes("Local continuation at fixed x₀ + μ","Mass ratio μ","Stability index • asinh scale")
            x=[q.model.mu for q in r]
            for name,col in (("nu",BLUE),("nu_z",GOLD)):
                self.plot.plot(x,np.arcsinh([getattr(q,name) for q in r]),pen=pen(col,2),symbol="o",symbolSize=5,symbolBrush=col)
            for y in [-1,1]:
                self.plot.addItem(pg.InfiniteLine(np.arcsinh(y),angle=0,pen=pen(GREEN,1,"dash")))
            end="Reached target" if abs(x[-1]-target)<1e-14 else "Stopped early at the local correction limit"
            self.status.setText(f"{end} • μ = {x[-1]:.14g}. Blue is planar, orange vertical. "
                                f"{sum(q.stable for q in r)}/{len(r)} samples meet both strict linear stability tests.")
        elif k==2:
            self.axes("Downward crossings at the seed’s C","x − x₀ [DU]","ẋ [VU]")
            cm=pg.colormap.get("turbo")
            for j,(x,y) in enumerate(r):
                self.plot.plot(x,y,pen=None,symbol="o",symbolSize=3,symbolPen=None,symbolBrush=cm.mapToQColor(j/max(len(r)-1,1)))
            self.plot.setXRange(-span*3,span*3)
            near = np.concatenate([np.abs(y[np.abs(x)<3*span]) for x,y in r]) if r else []
            limit = max(1e-12,1.1*np.percentile(near,98)) if len(near) else span*12
            self.plot.setYRange(-limit,limit)
            self.status.setText(f"{len(r)} fixed-C starts • up to 120 crossings per start. Zoom out for distant returns. "
                                "A finite set of returns cannot establish nonlinear stability.")
        elif k==3:
            q=r["mid"]
            self.axes("Local planar stability interval • (2,1)","Far-side distance relative to ν ≈ 0 [m]","Planar index")
            pts=r["samples"]
            x=[(a.x1-q.x1)*q.model.lstar*1000 for a in pts]
            y=[a.nu for a in pts]
            self.plot.addItem(pg.LinearRegionItem((-1,1),orientation="horizontal",movable=False,brush=pg.mkBrush(50,192,147,30)))
            self.plot.plot(x,y,pen=pen(BLUE,1.5),symbol="o",symbolSize=9,symbolBrush=BLUE)
            self.plot.plot([x[0],x[-1]],[y[0],y[-1]],pen=None,symbol="d",symbolSize=16,symbolBrush=GOLD)
            self.plot.setTitle(f"Earth–Moon (2,1) • {abs(x[-1]-x[0]):.4f} m between planar boundaries")
            self.status.setText(f"Local span {abs(x[-1]-x[0]):.4f} m • C = {q.C:.15f} • T = {q.period:.9f} TU. "
                "AAS 25-621 Tables 3–4 give 4.23 km. Diamonds show the planar boundaries. "
                "Whether the same branch and observable were used remains open.")
