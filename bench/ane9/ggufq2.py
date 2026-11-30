# Minimal GGUF reader for Q2_0 ternary tensors -> (codes uint8 0/1/2 [N,K], scales fp16 [N,K/128]).
import numpy as np, struct, mmap
PATH = "models/Ternary-Bonsai-2.5-27B-Q2_0.gguf"
class Gguf:
    def __init__(self, path=PATH):
        f = open(path, "rb"); self.mm = mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ); self.off = 4
        assert mm[:4] == b"GGUF"
        self.rd("I"); nt = self.rd("Q"); nkv = self.rd("Q"); align = 32; self.meta = {}
        for _ in range(nkv):
            k = self.rstr(); t = self.rd("I"); v = self.rval(t); self.meta[k] = v
            if k == "general.alignment": align = v
        self.infos = {}
        for _ in range(nt):
            n = self.rstr(); nd = self.rd("I"); dims = [self.rd("Q") for _ in range(nd)]; t = self.rd("I"); o = self.rd("Q")
            self.infos[n] = (dims, t, o)
        self.data0 = (self.off + align - 1) // align * align
    def rd(self, fmt):
        v = struct.unpack_from("<" + fmt, self.mm, self.off); self.off += struct.calcsize("<" + fmt); return v[0]
    def rstr(self):
        n = self.rd("Q"); s = self.mm[self.off:self.off + n].decode(); self.off += n; return s
    def rval(self, t):
        if t == 8: return self.rstr()
        if t == 9:
            et = self.rd("I"); n = self.rd("Q"); return [self.rval(et) for _ in range(n)]
        return self.rd({0:"B",1:"b",2:"H",3:"h",4:"I",5:"i",6:"f",7:"?",10:"Q",11:"q",12:"d"}[t])
    def q2(self, name):
        dims, t, o = self.infos[name]; K, N = dims[0], dims[1]; nb = K // 64
        raw = np.frombuffer(self.mm, dtype=np.uint8, count=N * nb * 18, offset=self.data0 + o).reshape(N, nb, 18)
        d = raw[:, :, :2].copy().view(np.float16).reshape(N, nb)
        q = raw[:, :, 2:]
        codes = np.empty((N, nb, 16, 4), np.uint8)
        for s in range(4): codes[..., s] = (q >> (2 * s)) & 3
        return codes.reshape(N, K), d[:, ::2].copy()
    def f32(self, name):
        dims, t, o = self.infos[name]; n = int(np.prod(dims)); assert t == 0
        return np.frombuffer(self.mm, dtype=np.float32, count=n, offset=self.data0 + o).reshape(dims[::-1])
