"""Experiment C, Figure 4(c). Holling types II and III on the critical curve.

Full one-dimensional finite-volume calculation on [0,1] with zero flux.
The two consumer equations and the resource equation are integrated throughout.
No switch to the homogeneous ODE, clipping, or resetting of the spatial profiles.
"""
import os
for key in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
from paths import OUT
import csv, json, time
import numpy as np
import scipy
from scipy.integrate import solve_ivp

LAWS = {"II": (1,.2), "III": (2,.2)}
T = np.r_[0., np.geomspace(.001, 1.e5, 801)]
TF = float(T[-1])

def response(w, law):
    m,h=LAWS[law]
    z=w**m
    return z/(1+h*z)

def initial(n):
    x=(np.arange(n)+.5)/n
    return np.vstack((.5+.3*np.cos(np.pi*x),.5+.3*np.cos(2*np.pi*x),
                      1+.5*np.cos(np.pi*x)))

def solve(n,law,rtol=1e-9,atol=1e-12,method="BDF",direct=False,times=T):
    """Centered algebra for reaction terms reduces cancellation at large t."""
    def lap(y):
        flux=np.diff(y)*n*n
        d=np.empty_like(y)
        d[0]=flux[0]
        d[-1]=-flux[-1]
        d[1:-1]=np.diff(flux)
        return d
    def rhs(t,y):
        u,v,w=y.reshape(3,n)
        f=response(w,law)
        if direct:
            total=u.mean()+v.mean()
            a=-3*u+v+total
            b=-3*v+u+total
        else:
            # a=N-3u+v=2(v-u)+(mean(u)-u)+(mean(v)-v), N=mean(u+v).
            du,dv=u-u[0],v-v[0]
            dev=(du.mean()-du)+(dv.mean()-dv)
            a=dev+2*(v-u)
            b=dev+2*(u-v)
        return np.concatenate((lap(u)+u*(f+a),5*lap(v)+v*(f+b),
                               lap(w)+w*(1-w)-f*(u+v)))
    def jac(t,y):
        u,v,w=y.reshape(3,n)
        m,h=LAWS[law]
        f=response(w,law)
        df=m*w**(m-1)/(1+h*w**m)**2
        j=np.zeros((3*n,3*n))
        j[:2*n,:2*n]=y[:2*n,None]/n
        i=np.arange(n)
        for k,d in [(0,1.),(n,5.),(2*n,1.)]:
            r=k+i[:-1]
            j[r,r+1]+=d*n*n
            j[r+1,r]+=d*n*n
            j[r,r]-=d*n*n
            j[r+1,r+1]-=d*n*n
        total=u.mean()+v.mean()
        j[i,i]+=f-6*u+v+total
        j[n+i,n+i]+=f-6*v+u+total
        j[i,n+i]+=u
        j[n+i,i]+=v
        j[i,2*n+i]=u*df
        j[n+i,2*n+i]=v*df
        j[2*n+i,i]=j[2*n+i,n+i]=-f
        j[2*n+i,2*n+i]+=1-2*w-df*(u+v)
        return j
    sol=solve_ivp(rhs,(0.,float(times[-1])),initial(n).ravel(),t_eval=times,method=method,
                  jac=None if direct else jac,rtol=rtol,atol=atol)
    if not sol.success or len(sol.t)!=len(times):
        raise RuntimeError(sol.message)
    return sol.y.reshape(3,n,-1)

def summarize(y):
    u,v,w=y
    return np.column_stack((np.mean(u,axis=0),np.mean(v,axis=0),np.mean(w,axis=0),
                            np.minimum(u.min(0),v.min(0)),np.maximum(u.max(0),v.max(0)),
                            w.min(0),w.max(0)))

def run():
    started=time.perf_counter()
    checked=[]
    summaries=[]
    out={}
    def trial(law,n,**kwargs):
        start=time.perf_counter()
        y=solve(n,law,**kwargs)
        sy=summarize(y)
        print(law,n,kwargs,'elapsed %.2f s'%(time.perf_counter()-start),
              'end',sy[-1,:3],'minimum',y.min(),flush=True)
        return y
    for law in ["III", "II"]:
        y=trial(law,200)
        sy=summarize(y)
        summaries.extend(([law,t,*a] for t,a in zip(T,sy)))
        out[law]={"mean_at_T":sy[-1,:3].tolist(),"min_reported":float(y.min()),
                  "max_spread_at_T":float(np.max(sy[-1,[4,6]]-sy[-1,[3,5]]))}
        if law == "III":
            for lo in (1e2,1e3,1e4):
                take=T>=lo
                out[law]["slope_from_%g"%lo]=np.polyfit(np.log(T[take]),np.log(sy[take,:3]),1)[0].tolist()
            out[law]["scaled_at_T"]=(sy[-1,:3]*[np.sqrt(2/TF),np.sqrt(2/TF),np.sqrt(2*TF)]).tolist()
        def check(label,coarse,fine):
            n=coarse.shape[1]
            tt=T[:coarse.shape[-1]]
            avg=fine.reshape(3,n,-1,len(tt)).mean(axis=2)
            delta=abs(coarse-avg)
            dmean=abs(coarse.mean(1)-fine.mean(1))
            checked.append([law,label,n,fine.shape[1],tt[-1],delta.max(),delta[:,:,tt>=1].max(),
                            *dmean[:,-1],np.max(dmean[:2]/fine[:2].mean(1))])
        y100=trial(law,100)
        check("space",y100,y)
        if law=="III":
            y400=trial(law,400)
            check("space",y,y400)
            tight=trial(law,200,rtol=1e-10,atol=1e-13)
            check("time",y,tight)
            alt=solve(50,law,rtol=1e-9,atol=1e-12,method="Radau",direct=True,times=T[T<=100.])
            check("Radau",trial(law,50)[:,:,:alt.shape[2]],alt)
        else:
            check("time",y100,trial(law,100,rtol=1e-10,atol=1e-13))
    with (OUT/"series.csv").open("w",newline="") as f:
        wr=csv.writer(f)
        wr.writerow("law t u_mean v_mean w_mean uv_min uv_max w_min w_max".split())
        wr.writerows(summaries)
    with (OUT/"checks.csv").open("w",newline="") as f:
        wr=csv.writer(f)
        wr.writerow("law check N1 N2 final_t max_field_error all_fields_after_t1 final_abs_u_mean final_abs_v_mean final_abs_w_mean max_rel_consumer_mean".split())
        wr.writerows(checked)
    info={"numpy":np.__version__,"scipy":scipy.__version__,"T":TF,"results":out}
    (OUT/"summary.json").write_text(json.dumps(info,indent=2))
    print('Done in %.2f s'%(time.perf_counter()-started),flush=True)

if __name__=="__main__":
    run()
