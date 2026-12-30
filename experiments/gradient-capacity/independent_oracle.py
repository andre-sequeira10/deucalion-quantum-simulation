"""Independent small dense NumPy oracle, copied unchanged from validated parent study."""
import numpy as np

def independent_six_qubit_check(angles):
    """Small NumPy gate-matrix oracle, independent of PennyLane/autograd."""
    n=6
    cnot=np.array([[1,0,0,0],[0,1,0,0],[0,0,0,1],[0,0,1,0]],dtype=complex)
    signs=np.array([1]*(2**(n-1))+[-1]*(2**(n-1)))
    def value(x):
        state=np.zeros([2]*n,dtype=np.complex128);state[(0,)*n]=1
        def apply(matrix,wires):
            nonlocal state
            order=list(wires)+[w for w in range(n) if w not in wires]
            transformed=matrix@np.transpose(state,order).reshape(2**len(wires),-1)
            state=np.transpose(transformed.reshape([2]*n),np.argsort(order))
        def ry(t):
            c,s=np.cos(t/2),np.sin(t/2)
            return np.array([[c,-s],[s,c]])
        def rx(t):
            c,s=np.cos(t/2),np.sin(t/2)
            return np.array([[c,-1j*s],[-1j*s,c]])
        for i in range(len(x)//3):
            a,b=i%n,(i+1)%n
            apply(ry(x[3*i]),[a]);apply(rx(x[3*i+1]),[b]);apply(cnot,[a,b])
            apply(ry(x[3*i+2]),[b]);apply(cnot,[b,a])
        assert abs(np.linalg.norm(state)-1)<1e-12
        return float(signs@(np.abs(state.ravel())**2))
    grad=[]
    for i in range(len(angles)):
        plus,minus=angles.copy(),angles.copy()
        plus[i]+=np.pi/2;minus[i]-=np.pi/2
        grad.append((value(plus)-value(minus))/2)
    return value(angles),np.array(grad)
