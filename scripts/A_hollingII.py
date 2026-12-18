"""Experiment A with Holling type II uptake, Figure 2."""
import json
import numpy as np
from scipy.optimize import brentq
import sim
from paths import OUT


def save(name, data):
    (OUT / name).write_text(json.dumps(data, indent=2), encoding='utf-8')


def holling():
    p = dict(sim.A)
    h = 0.2
    F = lambda w: w / (1 + h*w)
    p['F1'] = p['F2'] = F
    ws = brentq(lambda w: 4*F(w)/2.9 - (2-w)*(1+h*w), 0, 2, xtol=1e-14)
    us = vs = 2*F(ws)/2.9
    te = np.linspace(0, 40, 401)
    out = {'h': h, 'steady': [us, vs, ws],
           'S1_lhs': us/4, 'S1_rhs': F(ws), 'meshes': {}}
    for N in (100, 200):
        x, sol = sim.run(N, p, 40, te, rtol=1e-10, atol=1e-13)
        errors = np.array([np.abs(sol.y[i*N:(i+1)*N]-z).max(axis=0)
                           for i,z in enumerate([us,vs,ws])])
        _, rhs = sim.make_rhs(N, p)
        rec = {'N': N, 'rtol': 1e-10, 'atol': 1e-13,
               'final_error_inf': float(errors[:,-1].max()),
               'minimum_over_run': float(sol.y.min()),
               'final_rhs_residual_inf': float(abs(rhs(40,sol.y[:,-1])).max()),
               'x': x.tolist(), 't': te.tolist(), 'errors': errors.tolist(),
               'profiles_t2': sol.y[:,20].reshape(3,N).tolist()}
        out['meshes'][str(N)] = rec
        print('Holling II', N, {k:rec[k] for k in ['final_error_inf','minimum_over_run','final_rhs_residual_inf']}, flush=True)
    out['mesh_difference_t2'] = float(np.max(abs(
        np.asarray(out['meshes']['100']['profiles_t2'])-
        np.asarray(out['meshes']['200']['profiles_t2']).reshape(3,100,2).mean(axis=2))))
    save('A_hollingII.json', out)
    print({k:v for k,v in out.items() if k!='meshes'}, flush=True)


if __name__ == "__main__":
    holling()
