"""Independent Radau check in cell-difference coordinates, including the slow tail."""
import run_critical as base
import numpy as np
from scipy.integrate import solve_ivp
import json

def pack(y):
    # x and r are the midpoint and half-difference of u and v in the first cell.
    y=np.asarray(y)
    u,v,w=y[:,0]
    return np.r_[.5*(u+v),.5*(u-v),w,(y[:,1:]-y[:,[0]]).ravel()]

def unpack(a):
    x,r,w=a[:3]
    return np.array([x+r,x-r,w])[:,None]+np.column_stack((np.zeros(3),a[3:].reshape(3,-1)))

def rhs(t,a):
    x,r,w=a[:3]
    du,dv,dw=ds=np.column_stack((np.zeros(3),a[3:].reshape(3,-1)))
    n=du.size
    lu,lv,lw=np.array([[1.],[5.],[1.]])*n**2*np.diff(np.pad(ds,((0,0),(1,1)),mode='edge'),n=2,axis=1)
    f=w**2/(1+.2*w**2)
    # F(w+dw)-F(w) expressed without subtracting nearly equal values.
    df=dw*(2*w+dw)/((1+.2*w**2)*(1+.2*(w+dw)**2))
    g=f+du.mean()+dv.mean()
    xdot=.5*(lu[0]+lv[0])+x*g-4*r*r
    rdot=.5*(lu[0]-lv[0])+r*(g-4*x)
    wdot=lw[0]+w*(1-w)-2*x*f
    udot=lu-lu[0]+du*(g-4*r)+(x+r+du)*(df-3*du+dv)
    vdot=lv-lv[0]+dv*(g+4*r)+(x-r+dv)*(df+du-3*dv)
    wdiff=lw-lw[0]+dw*(1-2*w-dw)-f*(du+dv)-df*(2*x+du+dv)
    return np.r_[xdot,rdot,wdot,udot[1:],vdot[1:],wdiff[1:]]

def check_jac():
    # Intercept the public solver call to test the derivative at the initial profiles.
    class Checked(Exception): pass
    errors={}
    orig=base.solve_ivp
    def test(fun,span,y0,**kw):
        jac=kw["jac"](0,y0)
        h=1.e-5
        diff=np.column_stack([(fun(0,y0+h*d)-fun(0,y0-h*d))/(2*h) for d in np.eye(len(y0))])
        np.testing.assert_allclose(diff,jac,rtol=3e-7,atol=1e-7)
        errors[law]=float(abs(diff-jac).max())
        if law=='III':
            np.testing.assert_allclose(pack(fun(0,y0).reshape(3,-1)),
                                       rhs(0,pack(y0.reshape(3,-1))),rtol=1e-9,atol=1e-9)
        raise Checked
    try:
        base.solve_ivp=test
        for law in base.LAWS:
            try:
                base.solve(30,law)
            except Checked:
                pass
    finally:
        base.solve_ivp=orig
    return errors

if __name__=='__main__':
    report={'jacobian_central_difference_N30':check_jac()}
    n=50
    # Radau obtains its own Jacobian by finite differences in these new variables.
    sol=solve_ivp(rhs,(0.,base.TF),pack(base.initial(n)),method='Radau',
                  t_eval=base.T,rtol=1.e-10,atol=1.e-13)
    assert sol.success,sol.message
    reference=np.stack([unpack(a) for a in sol.y.T],axis=-1)
    result=base.solve(n,'III')
    maxerr=np.max(np.abs(reference-result),axis=(1,2))
    rel=np.max(np.abs(reference-result)/np.abs(reference),axis=(1,2))
    report['comparison_N50']={'T':float(sol.t[-1]),'max_abs_per_field':maxerr.tolist(),
        'max_relative_per_field':rel.tolist(),'Radau_terminal_means':reference[:,:,-1].mean(1).tolist()}
    print(json.dumps(report,indent=2))
    assert np.all(rel<1e-6)
    (base.OUT/'radau.json').write_text(json.dumps(report,indent=2))
