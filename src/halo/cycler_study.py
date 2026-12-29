"""Local experiments from Ross & Roberts-Tsoukkas, Phys. Rev. E 114 L052201
(2026), Table I. https://doi.org/10.1103/6jy8-bls1
"""
import numpy as np
from .models import CR3BP
from .discovery import system_data, measure, _Planar


# mu, crossing counts, x0, C, period, planar and vertical stability indices
cases = [
    (.001, (1,1), -.647047499999966, 3.031605708907296, 14.774502790974823, .4121, -.2943),
    (.012150584270572, (1,1), -.768217354461248, 3.151175879917331, 10.291893641936499, .8210, .6358),
    (.012150584270572, (3,3), -.322477620583087, 3.183379082910527, 19.503763587070285, .9855, .6207),
    (.1, (3,2), -.694376003123377, 3.573367616904619, 12.295263874014290, .5686, .9175),
    (.3, (3,1), -.804725783387797, 3.701958166478617, 9.094576400494693, .0294, .8307),
    (.5, (1,1), -.519689929077496, 3.628400000000000, 2.930671187154082, -.5989, -.8281),
]

def model(mu):
    return CR3BP(mu=mu, lstar=1., tstar=1., primaries=("P1","P2"))


def printed(index):
    mu,k,x,C,T,sp,sv=cases[index]
    m=model(mu)
    v=-np.sqrt(float(m.jacobi(np.array([x,0.,0.,0.,0.,0.]))) - C)
    return measure(system_data(m),x,v,T/2)


def correct(mu, initial, klass):
    """Continue at fixed primary-relative x. Solve y = vx = 0 at half period."""
    sys=system_data(model(mu))
    shooting=_Planar(sys,1.)
    z=np.array(initial,float)
    for _ in range(14):
        f,J=shooting.FJ(z)
        if f is None or not np.all(np.isfinite(f)):
            return None
        if np.linalg.norm(f)<5e-10:
            q=measure(sys,*z)
            if q.klass==klass and q.defect<1e-8 and abs(q.half/initial[2]-1)<.02:
                return q
            return None
        try:
            step=np.linalg.solve(J[:,1:],f)
        except np.linalg.LinAlgError:
            return None
        if np.linalg.norm(step)>.1:
            return None
        z[1:]-=step
    return None


def track(index,target,n,progress,cancel):
    if not 0<target<=.5 or n<1:
        raise ValueError("Choose 0 < μ ≤ 0.5 and a positive number of steps.")
    q=printed(index)
    start=q.model.mu
    fixed=q.x0+start
    points=[q]
    step=(target-start)/n
    for _ in range(3*n):
        if cancel() or abs(target-q.model.mu)<1e-15:
            break
        dm=np.sign(step)*min(abs(step),abs(target-q.model.mu))
        mu=q.model.mu+dm
        guess=np.array([fixed-mu,q.vy0,q.half])
        if len(points)>1:
            prev=points[-2]
            guess[1:]+=dm/(q.model.mu-prev.model.mu)*np.array([q.vy0-prev.vy0,q.half-prev.half])
        trial=correct(mu,guess,q.klass)
        if trial is None:
            step*=.5
            if abs(step)<1e-12:
                break
            continue
        points.append(trial)
        q=trial
        progress(f"μ = {mu:.12g}   class {q.klass}   defect {q.defect:.1e}")
    return points


def islands(index,span,progress,cancel):
    """Sample neighbouring starts on the downward y=0 section at fixed C."""
    from .poincare import follow
    q=printed(index)
    m=q.model
    x=np.tile(q.state,(16,1))
    x[:,0]+=span*np.linspace(-1,1,len(x))
    x[:,4]=0
    speed2=m.jacobi(x)-q.C
    x=x[speed2>0]
    x[:,4]=-np.sqrt(speed2[speed2>0])
    result=[]
    for j,state in enumerate(x):
        if cancel():
            break
        progress(f"Return map {j+1}/{len(x)}")
        u,v,*_=follow(m,"down",state[None,:],120)
        result.append((u[0]-q.x0,v[0]))
    return result
