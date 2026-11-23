import pickle, pickletools, sys, io, numpy as np
ALLOWED={("numpy.core.multiarray","_reconstruct"),("numpy._core.multiarray","_reconstruct"),("numpy","ndarray"),("numpy","dtype"),
         ("numpy.core.multiarray","scalar"),("numpy._core.multiarray","scalar")}
def globals_in(path):
    g=set(); ops=list(pickletools.genops(open(path,"rb")))
    for i,(op,arg,pos) in enumerate(ops):
        if op.name=="GLOBAL": g.add(tuple(arg.split(" ",1)))
        if op.name=="STACK_GLOBAL":
            strs=[a for o,a,p in ops[max(0,i-4):i] if o.name in ("SHORT_BINUNICODE","BINUNICODE","UNICODE")]
            g.add(tuple(strs[-2:]))
    return g
class Safe(pickle.Unpickler):
    def find_class(self, m, n):
        if (m,n) in ALLOWED: return super().find_class(m,n)
        raise pickle.UnpicklingError(f"blocked {m}.{n}")
def load(path): return Safe(open(path,"rb")).load()
if __name__=="__main__":
    for p in sys.argv[1:]: print(p, globals_in(p))
