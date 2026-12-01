import ctypes, functools, time, os
import jax, jax.numpy as j, numpy as np
from scacchi.native_binned import kata_tf_train_linear as mod
from pathlib import Path
build_dir = Path(os.environ['SIGNED_GEMM_BUILD_DIR'])
vendor=ctypes.CDLL(str(build_dir / 'vendor.so'))
jax.ffi.register_ffi_target('scratch_vendor_i8',jax.ffi.pycapsule(vendor.ScratchVendorInt8),platform='CUDA',api_version=1)
def gemm(a,b,dw):
    g,m,n=a.shape[0], a.shape[2 if dw else 1],b.shape[2 if dw else 1]
    shape=[jax.ShapeDtypeStruct((g,m,n),j.int32),jax.ShapeDtypeStruct((32*1024*1024,),j.uint8)]
    return jax.ffi.ffi_call('scratch_vendor_i8',shape)(a,b,dw=np.int64(dw))[0]
def normal(a,b,rs,cs,variant):
    if variant!='vendor':return mod._int8_product(a,b,rs,cs,j.bfloat16)
    return (gemm(a[None],b[None],False)[0].astype(j.float32)*rs[:,None]*cs[None,:]).astype(j.bfloat16)
def dw(a,b,scales,variant):
    if variant=='vendor':s=gemm(a,b,True)
    elif variant=='vendorTN':s=gemm(a.transpose(0,2,1),b.transpose(0,2,1),False)
    else:s=jax.lax.dot_general(a,b,(((1,),(1,)),((0,),(0,))),preferred_element_type=j.int32)
    return j.sum(s.astype(j.float32)*scales[:,None,:],axis=0)
def whole(x,w,grad,key,routes):
    xq,xs=mod._int8_pack(x,j.ones((1,)),j.uint32(0),0)
    wq,ws=mod._int8_pack(w.T,j.ones((1,)),j.uint32(0),0)
    dy,rs,dwq,cs=mod._int8_grad_operands(grad,xs,ws,jax.random.bits(key,(2,),j.uint32))
    m,k=xq.shape;n=grad.shape[1];ch=mod._chunk_size(m);g=dwq.shape[0]//ch
    return (normal(xq,wq,xs,ws,routes[0]),normal(dy,wq.T,rs,j.ones((k,)),routes[1]),
            dw(xq.reshape(g,ch,k),dwq.reshape(g,ch,n),cs.reshape(g,n),routes[2]))
def compare(label,fn,args,variants,reps=12):
    fs=[];out=None
    for v in variants:
        f=jax.jit(functools.partial(fn,**{'routes' if label=='whole' else 'variant':v}))
        try:
            result=jax.block_until_ready(f(*args))
        except Exception as e:
            print('UNAVAILABLE',label,v,str(e).splitlines()[-1],flush=True)
            continue
        if out is None:out=result
        else:
            errors=[]
            for actual,expect in zip(jax.tree.leaves(result),jax.tree.leaves(out)):
                act=actual.astype(j.float32);ref=expect.astype(j.float32)
                errors.append(float(j.sqrt(j.mean((act-ref)**2)/j.mean(ref**2))))
            if max(errors)>1e-6: print('ERROR',label,v,errors,flush=True)
        fs.append((v,f))
    ts={repr(v):[] for v,f in fs}
    for i in range(reps):
        for v,f in fs[i%len(fs):]+fs[:i%len(fs)]:
            start=time.perf_counter();jax.block_until_ready(f(*args));ts[repr(v)].append(1e6*(time.perf_counter()-start))
    print('TIMING',label,{v:round(float(np.median(t)),2) for v,t in ts.items()},flush=True)
    return min(fs,key=lambda item:np.median(ts[repr(item[0])]))[0]
key=jax.random.key(317)
jax.ffi.register_ffi_target('scratch_vendor_zero',jax.ffi.pycapsule(ctypes.CDLL(str(build_dir / 'vendor0.so')).ScratchVendorInt8),platform='CUDA',api_version=1)
for side in [4096,8192]:
    a=j.full((1,side,4096),1,dtype=j.int8);b=j.full((1,4096,4096),2,dtype=j.int8)
    fn=jax.jit(lambda x,y:gemm(x,y,False));result=fn(a,b);jax.block_until_ready(result);print('dense-check',side,int(result[0,0,0]),flush=True)
def gemm(a,b,dw):
    assert dw
    g,m,n=a.shape[0],a.shape[2],b.shape[2]
    shape=jax.ShapeDtypeStruct((g,m,n),j.int32)
    return jax.ffi.ffi_call('scratch_vendor_zero',shape)(a,b,dw=np.int64(dw))
for c,n in [(192,576),(192,192)]:
    print('SHAPE',82944,c,n,flush=True)
    x=jax.random.normal(key,(82944,c),j.bfloat16);w=jax.random.normal(key,(c,n));grad=jax.random.normal(key,(82944,n),j.bfloat16)
    compare('whole',whole,(x,w,grad,key),[('native',)*3,('native','native','vendor')],reps=40)
