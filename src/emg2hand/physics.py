"""Reduced-order proof of concept, NOT a calibrated human wrist or MyoHand."""
import numpy as np
from dataclasses import dataclass
@dataclass(frozen=True)
class Wrist:
    inertia: float=.015
    damping: float=.18
    stiffness: float=.6
    moment_arm: float=.025
    max_force: float=100.
    activation_tau: float=.06
    def rollout(self,u,dt,initial=(0.,0.,0.,0.)):
        u=np.asarray(u,float)
        if u.ndim!=2 or u.shape[1]!=2 or not np.isfinite(u).all() or np.any((u<0)|(u>1)) or not 0<dt<=.002: raise ValueError('expected bounded excitations and dt <= 2 ms')
        q,v,a,b=map(float,initial);out=np.empty((len(u),6))
        for i,(uf,ue) in enumerate(u):
            w=1-np.exp(-dt/self.activation_tau);a+=w*(uf-a);b+=w*(ue-b)
            torque=self.moment_arm*self.max_force*(a-b)
            v+=dt*(torque-self.damping*v-self.stiffness*q)/self.inertia;q+=dt*v
            out[i]=q,v,a,b,torque,self.max_force*(a+b)
        return out
