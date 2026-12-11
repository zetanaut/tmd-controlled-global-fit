"""Correct a curved feasibility boundary before reducing the proposed fit step."""
import numpy as np


def inward_correction(jac, margins, budget):
    """Minimum-norm displacement into the local feasible half spaces."""
    if not np.isfinite(margins).all() or np.min(margins)>=0:
        return None
    rows=[]
    trial=np.zeros(jac.shape[1])
    buffer=min(.0002,max(1.e-7,-.05*float(np.min(margins))))
    for _ in range(16):
        predicted=margins+jac@trial
        row=int(np.argmin(predicted))
        if predicted[row]>=0:
            return trial
        if row in rows:
            return None
        rows.append(row)
        mat=jac[rows]
        norm=np.linalg.norm(mat,axis=1)
        if np.min(norm)<1.e-14:
            return None
        mat=mat/norm[:,None]
        rhs=(buffer-margins[rows])/norm
        weights=np.linalg.lstsq(mat@mat.T,rhs,rcond=1.e-12)[0]
        trial=mat.T@weights
        if np.linalg.norm(trial)>budget:
            return None
    return None


def corrected_trial(state,x,current,step,out,record):
    point=x+step
    z=state(point,allow_signed=True)
    if z is None or not np.isfinite(z['margin']).all():
        return point,None
    if z['margin'].min()>=0:
        return point,z
    budget=.55*np.linalg.norm(step)
    original=point
    for iteration in range(3):
        displacement=inward_correction(current['A'],z['margin'],budget)
        if displacement is None:
            break
        new=point+displacement
        if np.linalg.norm(new-original)>budget:
            break
        next_state=state(new,allow_signed=True)
        if next_state is None or next_state['margin'].min()<=z['margin'].min():
            break
        point,z=new,next_state
        if z['margin'].min()>=0:
            record(out,'inward-trial',attempts=iteration+1,norm=float(np.linalg.norm(new-original)),
                   objective_decreased=bool(z['obj']<current['obj']))
            return point,z
    return point,None
