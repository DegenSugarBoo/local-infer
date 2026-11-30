# Build the 9B MTP sidecar (models/bonsai2-9b/bonsai2_9b_mtp_blk32.bin) without downloading the whole MTP GGUF:
# fetch only the blk.32 (next-token head) tensors by HTTP range from the PQ2_0-MTP-Q8_0 GGUF, convert Q8_0 -> Q4_0
# (llama.cpp reference rounding), and pack them in the order the engine loader expects.
# Usage:
#   curl -L -r 0-16777215 -o /tmp/mtp-head.bin https://huggingface.co/prism-ml/Ternary-Bonsai-2-9B-gguf/resolve/main/Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf
#   python3 tools/mkmtp9.py /tmp/mtp-head.bin models/bonsai2-9b/bonsai2_9b_mtp_blk32.bin
import struct, sys, urllib.request, numpy as np, concurrent.futures as cf
URL="https://huggingface.co/prism-ml/Ternary-Bonsai-2-9B-gguf/resolve/main/Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf"
head=open(sys.argv[1],"rb").read(); out=sys.argv[2]; pos=0
def r(fmt):
    global pos; v=struct.unpack_from("<"+fmt,head,pos); pos+=struct.calcsize("<"+fmt); return v
def rs():
    n,=r("Q"); global pos; v=head[pos:pos+n]; pos+=n; return v.decode()
SZ={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
_,_,nt,nkv=r("IIQQ"); align=32
for _ in range(nkv):
    k=rs(); t,=r("I")
    if t==8: rs()
    elif t==9:
        et,n=r("IQ")
        if et==8:
            for _ in range(n): rs()
        else: pos+=SZ[et]*n
    else:
        v=r({0:"B",1:"b",2:"H",3:"h",4:"I",5:"i",6:"f",7:"?",10:"Q",11:"q",12:"d"}[t])[0]
        if k=="general.alignment": align=v
T={}
for _ in range(nt):
    n=rs(); nd,=r("I"); dims=r("Q"*nd); typ,=r("I"); off,=r("Q"); T[n]=(dims,typ,off)
data_off=(pos+align-1)//align*align
def nbytes(dims,typ):
    ne=int(np.prod(dims)); return {0:ne*4,8:ne//32*34}[typ]
def fetch(s,e,tries=8):
    for _ in range(tries):
        try:
            d=urllib.request.urlopen(urllib.request.Request(URL,headers={"Range":"bytes=%d-%d"%(s,e)}),timeout=90).read()
            if len(d)==e-s+1: return d
        except Exception: pass
    raise IOError("fetch failed %d"%s)
def get(name):
    dims,typ,off=T[name]; nb=nbytes(dims,typ); s=data_off+off; CH=8<<20
    parts=[(a,min(a+CH,s+nb)-1) for a in range(s,s+nb,CH)]
    with cf.ThreadPoolExecutor(16) as ex: blob=b"".join(ex.map(lambda p: fetch(*p),parts))
    return dims,typ,blob
def q8_to_q4(blob):
    b=np.frombuffer(blob,dtype=np.uint8).reshape(-1,34)
    d=b[:,:2].copy().view(np.float16).astype(np.float32)[:,0]
    x=b[:,2:].view(np.int8).astype(np.float32)*d[:,None]          # [nblk,32]
    # llama.cpp quantize_row_q4_0_ref
    idx=np.argmax(np.abs(x),axis=1); mx=x[np.arange(len(x)),idx]
    dd=mx/-8.0; inv=np.where(dd!=0,1.0/np.where(dd!=0,dd,1),0.0)
    q=np.minimum(15,(x*inv[:,None]+8.5).astype(np.int8)).astype(np.uint8)
    qs=(q[:,:16]|(q[:,16:]<<4)).astype(np.uint8)
    o=np.empty((len(x),18),dtype=np.uint8); o[:,:2]=dd.astype(np.float16).view(np.uint8).reshape(-1,2); o[:,2:]=qs
    return o.tobytes()
order=["attn_k","attn_k_norm","attn_norm","attn_output","attn_q","attn_q_norm","attn_v","ffn_down","ffn_gate","ffn_up",
       "nextn.eh_proj","nextn.enorm","nextn.hnorm","nextn.shared_head_norm","post_attention_norm"]
with open(out,"wb") as f:
    for o in order:
        dims,typ,blob=get("blk.32."+o+".weight")
        f.write(q8_to_q4(blob) if typ==8 else blob)
        print(o,dims,"Q8->Q4" if typ==8 else "f32",flush=True)
print("wrote",out)
