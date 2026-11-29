"""Portable model4 graph reconstruction from a frozen small parent and fit.

No physics, GPU, downloads, external repository imports or original training.
Default inputs/output are relative to this script, independent of working dir.
"""
from pathlib import Path
import argparse, copy, hashlib, json
import numpy as np
import onnx
from onnx import helper, numpy_helper
HERE = Path(__file__).resolve().parent
PARENT_SHA = '23e0a4d04606c417bb4523ce6ac00454ad0f272f01cdbd36b31e5ef6e91237c2'
TARGET_SHA = '1c2756e3f2292f1d653d163028b4f98db4c001dcb2900f3b03c5c71042108780'
TRIG = ['strike_sin','strike_cos','strike_sin2','strike_cos2','p3_sin3','p3_cos3']
def sha_bytes(data): return hashlib.sha256(data).hexdigest()

def inject_self_phase(m, fit):
    g=m.graph; nodes=list(g.node); extra=[]
    def const(n,x,dtype=np.float32):
        n='sp_'+n;g.initializer.append(numpy_helper.from_array(np.asarray(x,dtype),n));return n
    def op(k,n,*a,**attrs):
        n='sp_'+n;extra.append(helper.make_node(k,list(a),[n],**attrs));return n
    def gather(n,idx,shape=None):
        v=op('Gather',n+'_flat','obs',const(n+'_idx',idx,np.int64),axis=1)
        return op('Reshape',n,v,const(n+'_shape',shape,np.int64)) if shape else v
    def dot(n,a,b):return op('ReduceSum',n,op('Mul',n+'_parts',a,b),const(n+'_axes',[2],np.int64),keepdims=0)
    def clip(n,x,lo,hi):return op('Clip',n,x,const(n+'_lo',lo),const(n+'_hi',hi))
    def piece(n,x,i):return op('Gather',n,x,const(n+'_idx',[i],np.int64),axis=1)
    #20 vectors ordered byhistory thenhand; all positions share current heading
    #coordinates, so subtraction then projection gives each sample's own frame.
    def ids(offset,byhand=False):return [h*108+offset+(hand*9 if byhand else 0)+k for h in range(10) for hand in (1,2) for k in range(3)]
    root=gather('root_pos',ids(3),[1,20,3]); wrist=gather('wrist_pos',ids(3,True),[1,20,3])
    xaxis=gather('xaxis',ids(6),[1,20,3]);zaxis=gather('zaxis',ids(9),[1,20,3])
    def perm(n,v,idx):return op('Gather',n,v,const(n+'_idx',idx,np.int64),axis=2)
    yaxis=op('Sub','yaxis',op('Mul','cross_a',perm('z120',zaxis,[1,2,0]),perm('x201',xaxis,[2,0,1])),op('Mul','cross_b',perm('z201',zaxis,[2,0,1]),perm('x120',xaxis,[1,2,0])))
    delta=op('Sub','relative_pos',wrist,root)
    local=[dot('local_'+axis,delta,basis) for axis,basis in zip('xyz',(xaxis,yaxis,zaxis))]
    vroot=gather('root_vel',ids(48),[1,20,3])
    vwrist=gather('wrist_vel',[h*108+48+hand*3+k for h in range(10) for hand in (1,2) for k in range(3)],[1,20,3])
    localv=dot('local_velocity',op('Sub','relative_velocity',vwrist,vroot),xaxis)
    wy=gather('omega_y',[h*108+1 for h in range(10) for hand in (1,2)])
    wz=gather('omega_z',[h*108+2 for h in range(10) for hand in (1,2)])
    xdot=op('Add','xdot',op('Sub','xdot_minus_yz',localv,op('Mul','omega_yz',wy,local[2])),op('Mul','omega_zy',wz,local[1]))
    center=np.eye(20,dtype=np.float32)
    for hand in (0,1):center[np.ix_(np.arange(hand,20,2),np.arange(hand,20,2))]-=.1
    xcenter=op('MatMul','centered_x',local[0],const('center_map',center/.1))
    feat=op('Concat','features',xcenter,xdot,axis=1)
    estimate=op('Add','estimate',op('MatMul','linear',feat,const('weights',fit['weights'])),const('bias',fit['bias']))
    square=op('ReduceSum','estimate_square',op('Mul','estimate_square_parts',estimate,estimate),const('norm_axes',[1],np.int64),keepdims=1)
    norm=op('Sqrt','estimate_norm',op('Max','estimate_safe',square,const('norm_epsilon',1e-8)))
    unit=op('Div','observed_unit',estimate,norm)
    amp=clip('amplitude_permission',op('Div','amplitude_raw',op('Sub','amplitude_above_floor',norm,const('norm_floor',.35)),const('norm_ramp',.35)),0.,1.)
    #0.4s after the nominal opening blend ends supplies >1 wrist cycle for the
    #observer. Full phase feedback at1.6s. These are manual safety parameters.
    start=clip('startup_permission',op('Div','startup_raw',op('Sub','startup_elapsed','strike_elapsed',const('startup_seconds',1.2)),const('startup_ramp',.4)),0.,1.)
    conf=op('Mul','confidence',amp,start)
    clock=op('Mul','clock_phase','strike_elapsed','strike_omega')
    cs=op('Sin','clock_sin',clock);cc=op('Cos','clock_cos',clock)
    clockvec=op('Concat','clock_unit',cs,cc,axis=1)
    mixed=op('Add','mixed',op('Mul','observed_weighted',unit,conf),op('Mul','clock_weighted',clockvec,op('Sub','clock_weight',const('one',1.),conf)))
    msq=op('ReduceSum','mixed_square',op('Mul','mixed_square_parts',mixed,mixed),const('mixed_axes',[1],np.int64),keepdims=1)
    mn=op('Sqrt','mixed_norm',op('Max','mixed_safe',msq,const('mixed_epsilon',1e-8)))
    phaseunit=op('Where','unit',op('Less','mixed_ambiguous',msq,const('ambiguity_floor',.01)),clockvec,op('Div','mixed_unit',mixed,mn))
    ps=piece('unit_sin',phaseunit,0);pc=piece('unit_cos',phaseunit,1)
    future=op('Mul','future','horizon','strike_omega');fs=op('Sin','future_sin',future);fc=op('Cos','future_cos',future)
    s=op('Add','future_phase_sin',op('Mul','sf_cf',ps,fc),op('Mul','cf_sf',pc,fs))
    c=op('Sub','future_phase_cos',op('Mul','cf_cf',pc,fc),op('Mul','sf_sf',ps,fs))
    ss=op('Mul','sin_square',s,s);cc2=op('Mul','cos_square',c,c)
    s2=op('Mul','double_sin',op('Mul','sin_cos',s,c),const('two',2.))
    c2=op('Sub','double_cos',cc2,ss)
    s3=op('Sub','triple_sin',op('Mul','sin3',s,const('three',3.)),op('Mul','sin_cubic4',op('Mul','sin_cubic',ss,s),const('four',4.)))
    c3=op('Sub','triple_cos',op('Mul','cos_cubic4',op('Mul','cos_cubic',cc2,c),const('four_cos',4.)),op('Mul','cos3',c,const('three_cos',3.)))
    fixed=op('Equal','fixed_clock',conf,const('zero',0.))
    for old,new in zip(TRIG,[s,c,s2,c2,s3,c3]):
        n=next(n for n in nodes if n.output[0]==old);n.output[0]='sp_fixed_'+old
        extra.append(helper.make_node('Where',[fixed,'sp_fixed_'+old,new],[old]))
    at=next(i for i,n in enumerate(nodes) if n.output[0]=='strike_basis');nodes[at:at]=extra
    del g.node[:];g.node.extend(nodes);onnx.checker.check_model(m,full_check=True)
    return m

def rename_node(node, prefix, remove=False):
    n = copy.deepcopy(node)
    if n.name:
        n.name = n.name[len(prefix):] if remove else prefix+n.name
    for arr in (n.input,n.output):
        for i,x in enumerate(arr):
            if x and x!='obs':
                if remove:
                    assert x.startswith(prefix)
                    arr[i]=x[len(prefix):]
                else: arr[i]=prefix+x
    return n

def topological(nodes, initializers):
    known={'obs'}|{v.name for v in initializers}; pending=list(nodes); out=[]
    while pending:
        for i,n in enumerate(pending):
            if all(not x or x in known for x in n.input):
                out.append(n); known.update(n.output); del pending[i]; break
        else: raise ValueError('Unknown or cyclic graph dependency')
    return out

def reconstruct(parent,fit):
    #Extract only active branch tensors/nodes. Parent already contains frozen
    #model3 and exact opening/height blend, so no second model file is needed.
    active=copy.deepcopy(parent)
    an=[rename_node(n,'active_',True) for n in parent.graph.node if n.output[0].startswith('active_')]
    ap=[]
    for p in parent.graph.initializer:
        if p.name.startswith('active_'):
            p=copy.deepcopy(p); p.name=p.name[len('active_'):]; ap.append(p)
    del active.graph.node[:]; active.graph.node.extend(an)
    del active.graph.initializer[:]; active.graph.initializer.extend(ap)
    active=inject_self_phase(active,fit)
    combined=copy.deepcopy(parent)
    cn=[rename_node(n,'active_') for n in active.graph.node]+[copy.deepcopy(n) for n in parent.graph.node if not n.output[0].startswith('active_')]
    cp=[]
    for p in active.graph.initializer:
        p=copy.deepcopy(p); p.name='active_'+p.name; cp.append(p)
    cp.extend(copy.deepcopy(p) for p in parent.graph.initializer if not p.name.startswith('active_'))
    del combined.graph.node[:]; combined.graph.node.extend(cn)
    del combined.graph.initializer[:]; combined.graph.initializer.extend(cp)
    #Keep the exact historical graph name; model4 is a filename rename only.
    combined.graph.name='opening_self_phase_r1'
    conf=next(n for n in cn if n.output[0]=='active_sp_confidence')
    conf.output[0]='domain_original_confidence'
    cn.extend([
        helper.make_node('Sub',['integrate_active_weight','domain_begin'],['domain_above_begin']),
        helper.make_node('Div',['domain_above_begin','domain_width'],['domain_raw']),
        helper.make_node('Clip',['domain_raw','domain_zero','domain_one'],['domain_permission']),
        helper.make_node('Mul',['domain_original_confidence','domain_permission'],['active_sp_confidence'])])
    for n,v in [('domain_begin',.95),('domain_width',.05),('domain_zero',0.),('domain_one',1.)]:
        combined.graph.initializer.append(numpy_helper.from_array(np.asarray(v,np.float32),n))
    ordered=topological(cn,combined.graph.initializer)
    del combined.graph.node[:]; combined.graph.node.extend(ordered)
    onnx.checker.check_model(combined,full_check=True)
    return combined

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--parent',type=Path,default=HERE/'parent23e0.onnx')
    p.add_argument('--fit',type=Path,default=HERE/'phase-fit.json')
    p.add_argument('--output',type=Path,default=HERE/'model4.onnx')
    a=p.parse_args(); raw=a.parent.read_bytes()
    if sha_bytes(raw)!=PARENT_SHA: raise ValueError('Frozen parent SHA mismatch')
    j=json.loads(a.fit.read_text(encoding='utf8'))
    fit={k:np.asarray(j[k],np.float32) for k in ('weights','bias','omega')}
    if fit['weights'].shape!=(40,2) or fit['bias'].shape!=(2,): raise ValueError('Unexpected fit shape')
    model=reconstruct(onnx.load_model_from_string(raw),fit); data=model.SerializeToString(); digest=sha_bytes(data)
    if digest!=TARGET_SHA: raise ValueError('Rebuilt model SHA mismatch: '+digest)
    if a.output.exists():
        if a.output.read_bytes()!=data: raise ValueError('Refusing to overwrite a different output')
    else:
        a.output.parent.mkdir(parents=True,exist_ok=True); a.output.write_bytes(data)
    print(json.dumps({'output':str(a.output.resolve()),'sha256':digest,'bytes':len(data),'status':'BYTE_EXACT_GRAPH_REBUILD','numpy':np.__version__,'onnx':onnx.__version__},ensure_ascii=False))

if __name__=='__main__': main()
