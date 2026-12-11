"""Damped Gauss--Newton subproblem with a feasible origin and nonnegative dual weights."""
import numpy as np
from scipy.optimize import lsq_linear,nnls


def projected_step(J,r,A,margins,radius,*,barrier=None,mu=0.):
    # Residual Gauss--Newton curvature plus the strongest linearized log-barrier rows.
    gradient=J.T@r
    if barrier is not None and mu:
        gradient-=mu*barrier.sum(axis=0)
        hot=np.sqrt(mu)*np.linalg.norm(barrier,axis=1)>.01*max(1.,np.linalg.norm(J,ord='fro'))
        if hot.any():
            J=np.vstack((J,np.sqrt(mu)*barrier[hot]))
    eigen,U=np.linalg.eigh(J.T@J)
    eigen=np.maximum(eigen,0.)
    score=U.T@gradient
    lam=max(1e-9,eigen[-1]*1e-9)
    for _ in range(64):
        free=-U@(score/(eigen+lam))
        if np.linalg.norm(free)<=radius:break
        lam*=2.
    def inverse(B):
        return U@((U.T@B)/(eigen+lam)[:,None])
    lower=-.8*np.maximum(margins,0.)
    step=free.copy()
    active=[]
    actions=[]
    for _ in range(64):
        violation=lower-A@step
        row=int(np.argmax(violation))
        if violation[row]<=1e-11 or row in active:break
        active.append(row)
        actions.append(inverse(A[row,:,None]).ravel())
        B=A[active];V=np.column_stack(actions)
        gram=B@V
        gram=(gram+gram.T)*.5
        scale=np.sqrt(np.maximum(np.diag(gram),1.e-26))
        unit=gram/(scale[:,None]*scale)
        # Redundant raw, mapped and numerical differences can name the same inequality.
        e,u=np.linalg.eigh((unit+unit.T)*.5)
        root=np.sqrt(np.maximum(e,1.e-14))
        factor=root[:,None]*u.T
        rhs=(lower[active]-B@free)/scale
        y=(u.T@rhs)/root
        try:
            dual=nnls(factor,y,maxiter=30*len(e)+100)[0]/scale
        except RuntimeError:
            dual=lsq_linear(factor,y,bounds=(0.,np.inf),method='bvls',tol=1.e-12).x/scale
        step=free+V@dual
    step*=min(1.,radius/max(1e-30,np.linalg.norm(step)))
    motion=A@step
    misses=motion<lower-1e-11
    if misses.any():
        step*=min(1.,float(np.min(lower[misses]/motion[misses])))
    slope=float(gradient@step)
    predicted=float(-2*slope-np.linalg.norm(J@step)**2)
    return step,active,dict(slope=slope,predicted=predicted,damping=float(lam),
                            step_norm=float(np.linalg.norm(step)),minimum=float(np.min(margins+A@step)),
                            constraints=len(active))
