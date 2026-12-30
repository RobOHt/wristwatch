"""A second opinion on ABC-130k that shares nothing with the estimator but the files.

No optical flow and no fitted model. The arm's log is used only to find the moments when the arm rests. Then only the gripper moves, so the pixels that change belong to it.
Their change is correlated with the change of the gripper's own log at each lag.
"""
import json, os
import glob,sys,numpy as np,av,cv2,collections
from mcap.reader import make_reader
from mcap_protobuf.decoder import DecoderFactory
from concurrent.futures import ProcessPoolExecutor as E
cv2.setNumThreads(1)
def one(p):
    out=[]
    r=make_reader(open(p,'rb'),decoder_factories=[DecoderFactory()]);T=collections.defaultdict(list);V=collections.defaultdict(list)
    for s,c,m,d in r.iter_decoded_messages(topics=[f'/{x}-{y}' for x in('left','right') for y in('wrist-camera','ee-state','arm-state')]):
        T[c.topic].append(m.log_time/1e6);V[c.topic].append(d)
    for side in('left','right'):
        try:
            tc=np.array(T[f'/{side}-wrist-camera'])[:1500];cc=av.CodecContext.create('h264','r');fr=[]
            for d in V[f'/{side}-wrist-camera'][:1500]:fr+=cc.decode(av.Packet(d.data))
            fr+=cc.decode(None);G=np.array([cv2.resize(f.to_ndarray(format='gray'),(64,48),interpolation=cv2.INTER_AREA) for f in fr]).astype(float);tc=tc[:len(G)]
            ts=np.array(T[f'/{side}-ee-state']);e=V[f'/{side}-ee-state'];fld=[f.name for f in e[0].DESCRIPTOR.fields if f.name!='timestamp'][0]
            g=np.array([np.atleast_1d(getattr(x,fld))[0] for x in e],float);tq=np.array(T[f'/{side}-arm-state']);q=np.array([list(x.position) for x in V[f'/{side}-arm-state']])
            t0=tc[0];tc=tc-t0;ts=ts-t0;tq=tq-t0
            D=np.abs(np.diff(G,axis=0)).reshape(len(G)-1,-1)
            still=np.abs(np.interp(tc[1:],tq,np.r_[0,np.linalg.norm(np.diff(q,axis=0),axis=1)]))
            # smooth stillness over +-6 frames so arm motion cannot leak in at any tested lag
            st=np.convolve(still,np.ones(13)/13,'same');gm=np.abs(np.interp(tc[1:]+0,ts,g)-np.interp(tc[:-1],ts,g))
            ok=st<np.percentile(st,40)
            gr=np.ptp(g)
            if ok.sum()<80:continue
            taus=np.arange(-200,201,10.);C=[]
            for u in taus:
                x=np.abs(np.interp(tc[1:]+u,ts,g)-np.interp(tc[:-1]+u,ts,g))[ok];Y=D[ok]
                if x.std()<1e-9:C.append(np.zeros(Y.shape[1]));continue
                x=(x-x.mean())/x.std();Yz=(Y-Y.mean(0))/(Y.std(0)+1e-6);C.append((x[:,None]*Yz).mean(0))
            C=np.array(C);top=np.argsort(-C.max(0))[:150];s=C[:,top].mean(1);i=int(s.argmax())
            out.append((side,int(taus[i]),round(float(s.max()),2),int(ok.sum())))
        except Exception as x:out.append((side,repr(x)[:80]))
    return p.split('/')[-1][:32],out
if __name__=='__main__':
    ps=[p for p in sorted(glob.glob(os.environ.get("WRISTWATCH_LAB", "lab") + "/mcap/*.mcap")) if not p.endswith('/a.mcap')]
    with E(5) as ex:
        R=[(n,*o) for n,x in ex.map(one,ps) for o in x if len(o)==4]
    good=[r for r in R if r[3]>=0.4];o=np.array([r[2] for r in good]);print(len(R),"arms,",len(good),"with a clear match, median",np.median(o),"ms,",int((abs(o-75)<=25).sum()),"within 50 to 100 ms",sorted(o.tolist()))
    json.dump(dict(arms=len(R),clear=len(good),median=float(np.median(o)),near=int((abs(o-75)<=25).sum()),readings=[dict(name=r[0],side=r[1],lag=r[2],match=r[3]) for r in R]),open(os.path.join(os.path.dirname(os.path.abspath(__file__)),"results_gripper.json"),"w"),indent=1)
