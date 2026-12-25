"""Random problems with parts that touch, to see whether contact works in general and not just for the examples somebody thought of.
Every one gets a random size (a tenth of a millimetre up to a metre), angle, stiffness, friction, load and often heat.
Each must find a rest, balance its loads to rounding, never rub harder than friction allows, and keep the parts out of each other.
python test/lumps.py [first] [last] [kinds|lumps|rounded] [size of the elements, 1 is normal]"""
import sys, os, math, random, time, signal; sys.path[:0] = [os.path.join(os.path.dirname(__file__), "..", "py"), os.path.dirname(__file__)]
import numpy as np, engine, cases, fast
from concurrent.futures import ProcessPoolExecutor
from cases import job, poly, mat, arc
PI = math.pi

def turnall(j, a, L):      # turns a problem by a and makes it L times as big
    c,s=math.cos(a),math.sin(a); f=lambda p:[L*(c*p[0]-s*p[1]),L*(s*p[0]+c*p[1])]
    for g in j['segs']:
        g['pts']=[f(p) for p in g['pts']]
        if g['h']: g['h']*=L
    j['mesh']['h']*=L
    for b in j['bcs']:
        for x,y in (('Fx','Fy'),('ux','uy')):
            if x in b or y in b: X,Y=b.get(x,0),b.get(y,0); b[x],b[y]=c*X-s*Y,s*X+c*Y
            if x=='ux' and x in b: b['ux']*=L; b['uy']*=L
    for k in j['contacts']: k['gap']=k.get('gap',0)*L
    return j
def make(seed, hot=.3):
    """One of seven kinds, by seed: a loose disc between two plates, a loose pin in a lug, a stack of blocks, a shrunk ring, a round punch, a loose wedge in a V, a bar over stops."""
    R=random.Random(seed); u=R.uniform; kind=['disc','pin','stack','ring','punch','wedge','bar'][seed%7]; mode=R.choice(['strain','stress']); mu=R.choice([0,.05,.15,.3,.6]); big=R.random()<.3
    E=[10**u(9,11.4) for _ in range(3)]; M=[mat(E=e,nu=u(.05,.42),alpha=10**u(-5.3,-4)) for e in E]; th=10.0; L=10**u(-1,3); a=u(0,2*PI); Em=min(E); s=[]; Q=u(.0003,.004)      # Q: load as a part of stiffness x size
    if kind=='disc':      # a loose disc between a base and a plate pressed on it
        r=10.; g1,g2=(0,0) if R.random()<.4 else (u(0,.02),u(0,.02)); H=u(8,20); B=u(14,30); y=r+g1; top=y+r+g2; fine=u(.3,.8)
        s+=[('bt',[[B,0],[0,0]],1,0,None),('bt',[[0,0],[-B,0]],1,0),('bs',[[-B,0],[-B,-H]],1,0),('bb',[[-B,-H],[B,-H]],1,0),('bs',[[B,-H],[B,0]],1,0)]
        s+=[('di',p,2,0,fine if i in(3,0) or i in(1,2) else None) for i,p in enumerate(arc((0,y),r,-PI/2,1.5*PI))]
        s+=[('pb',[[-B,top],[0,top]],3,0),('pb',[[0,top],[B,top]],3,0),('ps',[[B,top],[B,top+H]],3,0),('pt',[[B,top+H],[-B,top+H]],3,0),('ps',[[-B,top+H],[-B,top]],3,0)]
        b=[dict(kind='fixed',edges=['bb']),dict(kind='roller',edges=['ps']),dict(kind='force',edges=['pt'],Fx=0,Fy=-Q*.05*Em*r*1e-3*th*1e-3)]; a=R.choice([0,PI/2,PI]); K=[dict(id='k1',edges=['bt','di'],mu=mu),dict(id='k2',edges=['di','pb'],mu=R.choice([0,mu]))]; h=u(2.5,5)
    elif kind=='pin':      # a loose pin in a lug, pulled any way
        r=5.; c=u(.002,.1); W=u(9,16); h=u(1.2,3); ang=u(0,2*PI)
        s+=[('bb' if i==0 else 'os',[[[-W,-W],[W,-W],[W,W],[-W,W]][i],[[-W,-W],[W,-W],[W,W],[-W,W]][(i+1)%4]],1,0) for i in range(4)]+[('ho',p,0,1,.6) for p in arc((0,0),r+c,0,2*PI)]+[('pi',p,2,0,.6) for p in arc((0,0),r,0,2*PI)]
        P=Q*Em*r*1e-3*th*1e-3; b=[dict(kind='fixed',edges=['bb']),dict(kind='pull',P=P,ang=ang)]; K=[dict(id='k1',edges=['ho','pi'],mu=mu)]
    elif kind=='stack':      # three blocks of random width on each other, pressed and pushed sideways below the friction limit
        mu=max(mu,.15); y=0; h=u(3,6); ws=[u(20,40) for _ in range(3)]; ws[0]=max(ws)+4; b=[]
        for i,w in enumerate(ws):
            x=0 if i==0 else u(-2,2); t=u(6,14); q=[[x-w/2,y],[x+w/2,y],[x+w/2,y+t],[x-w/2,y+t]]; s+=[(f'{n}{i}',[q[k],q[(k+1)%4]],i+1,0) for k,n in enumerate('bsts')]; y+=t+.001
        P=Q*Em*ws[2]*1e-3*th*1e-3; b=[dict(kind='fixed',edges=['b0']),dict(kind='force',edges=['t2'],Fx=u(-.7,.7)*mu*P,Fy=-P)]; K=[dict(id='k1',edges=['t0','b1'],mu=mu),dict(id='k2',edges=['t1','b2'],mu=mu)]
    elif kind=='ring':      # a hub shrunk on a shaft, round about an axis or flat, with heat
        if R.random()<.6: mode='axi'; a=0
        ri,rf,ro=(0. if mode=='axi' and R.random()<.4 else u(2,5)),u(8,12),u(15,25); d=u(.0002,.002)*rf; h=u(1.2,2.5)
        if mode=='axi':
            l1,l2=u(15,30),u(8,14); s+=poly([[ri,0],[rf,0],[rf,l1],[ri,l1]],['b1','fa','sh','in'],1,0)+poly([[rf,3],[ro,3],[ro,3+l2],[rf,3+l2]],['hs','hs','hs','fb'],2,0)
            s=[g for g in s if g[0] not in('fa','fb')]+[('sh',[[rf,0],[rf,3]],1,0),('fi',[[rf,3],[rf,3+l2]],1,2),('sh',[[rf,3+l2],[rf,l1]],1,0)] if 3+l2<l1-1 else s
            if not any(g[0]=='fi' for g in s): return make(seed+7*1000,hot)
            b=[dict(kind='roller',edges=['b1'])]
            if ri==0: b.append(dict(kind='roller',edges=['in']))
        else:
            s+=[('in',p,0,1) for p in arc((0,0),ri,0,2*PI)]+[('fi',p,1,2) for p in arc((0,0),rf,0,2*PI)]+[('ou',p,2,0) for p in arc((0,0),ro,0,2*PI)]; b=[dict(kind='fixed',edges=['in'])]
        K=[dict(id='k1',edges=['fi'],mu=mu,gap=-d)]
    elif kind=='punch':      # a round-nosed punch, round about an axis, pushed by a force into a plate
        mode='axi'; a=0; r=u(4,20); w=u(3,.7*r) if .7*r>3 else 2.5; w=min(w,.8*r); ang=math.asin(w/r); H=u(6,15); B=u(12,25); g=R.choice([0,u(.001,.05)]); yn=g+r*(1-math.cos(ang)); h=u(1.5,3); f=u(.1,.3)
        s+=[('no',p,2,0,f) for p in arc((0,g+r),r,-PI/2,-PI/2+ang)]+[('sd',[[w,yn],[w,yn+10]],2,0),('tp',[[w,yn+10],[0,yn+10]],2,0),('ax',[[0,yn+10],[0,g]],2,0)]
        s+=[('ax',[[0,0],[0,-H]],1,0),('bo',[[0,-H],[B,-H]],1,0),('si',[[B,-H],[B,0]],1,0),('pl',[[B,0],[w,0]],1,0),('pl',[[w,0],[0,0]],1,0,f)]
        b=[dict(kind='roller',edges=['ax']),dict(kind='roller' if R.random()<.5 else 'fixed',edges=['bo']),dict(kind='force',edges=['tp'],Fx=0,Fy=-Q*.3*Em*w*w*1e-6)]; K=[dict(id='k1',edges=['no','pl'],mu=mu)]
    elif kind=='wedge':      # a loose block in a V, pushed down and a little sideways
        g=u(.0005,.01); al,be=u(.5,1.0),u(.5,1.0); D=12.; h=u(2,4); xl,xr=-D/math.tan(al),D/math.tan(be); yy=u(6,10)
        q=[[xl-8,-6],[xr+8,-6],[xr+8,D],[xr,D],[0,0],[xl,D],[xl-8,D]]; s+=poly(q,['bb','os','ot','v','v','ot','os'],1,0)
        q=[[0,g],[yy/math.tan(be),g+yy],[-yy/math.tan(al),g+yy]]; s+=poly(q,['w','wt','w'],2,0); P=Q*Em*8e-3*th*1e-3; b=[dict(kind='fixed',edges=['bb']),dict(kind='force',edges=['wt'],Fx=u(-.2,.2)*P,Fy=-P)]; K=[dict(id='k1',edges=['v','w'],mu=mu)]
    else:      # a bar bent over a round stop by a force at its end, sometimes also resting on a second one
        l=u(40,80); t=u(2,5); r=u(3,8); x1=u(.35,.7)*l; g=u(.001,.3); h=t/1.7; two=R.random()<.5; x2=x1+(l-x1)*u(.4,.7)
        s+=poly([[0,0],[l,0],[l,t],[0,t]],['lo','en','up','fx'],1,0)+[('st',p,2,0,.5 if i==1 else None) for i,p in enumerate(arc((x1,-g-r),r,0,PI))]+[('sb',p,2,0) for p in arc((x1,-g-r),r,PI,2*PI)]; K=[dict(id='k1',edges=['lo','st'],mu=mu)]
        b=[dict(kind='fixed',edges=['fx']),dict(kind='fixed',edges=['sb']),dict(kind='force',edges=['en'],Fx=0,Fy=-Q*.4*E[0]*(t*1e-3)**3*th*1e-3/(l*1e-3)**2*10)]
        if two: s+=[('s2',p,3,0,.5 if i==1 else None) for i,p in enumerate(arc((x2,-2*g-r),r,0,PI))]+[('s3',p,3,0) for p in arc((x2,-2*g-r),r,PI,2*PI)]; b.append(dict(kind='fixed',edges=['s3'])); K.append(dict(id='k2',edges=['lo','s2'],mu=mu))
    nd=max(max(g[2],g[3]) for g in s); ph=dict(structure=True,largeDeflection=big); j=job(s,[(f'r{i+1}',M[i]) for i in range(nd)],b,[],mode,th*L,h,ph,contacts=K)
    if R.random()<hot and kind in('ring','wedge','bar','disc','stack'):      # each part gets a temperature of its own on one of its edges
        ph['heat']=True; j['Tref']=20.0
        for i in range(nd): e=[g[0] for g in s if (g[2]==i+1)!=(g[3]==i+1) and 0 in g[2:4]] or [g[0] for g in s if i+1 in g[2:4]]; j['bcs'].append(dict(id=f'T{i}',kind='temperature',edges=[R.choice(e)],T=20.+u(-15,25)))
        if kind=='ring':      # warmed evenly, with a shaft that grows more than its hub, or the hub would rightly come loose
            for q in j['bcs'][-nd:]: q['T']=20.+20*R.random() if q is j['bcs'][-nd] else j['bcs'][-nd]['T']
            a_=sorted((M[0]['alpha'],M[1]['alpha'])); M[0]['alpha'],M[1]['alpha']=a_[::-1]
    for q in j['bcs']:      # forces grow with the size squared
        for f in ('Fx','Fy'):
            if f in q: q[f]*=L*L
    j=turnall(j,a,L); j['kind']=kind
    if kind=='pin':      # its own weight pulls the pin (its density is the load, the lug weighs next to nothing)
        q=j['bcs'].pop(); ph['weight']=True; j['gravity']=[math.cos(q['ang']+a),math.sin(q['ang']+a)]; j['domains'][1]['mat']['rho']=q['P']/(PI*25e-6*th*1e-3)/L; j['domains'][0]['mat']['rho']=1e-9*j['domains'][1]['mat']['rho']
    return j
def lump(seed):
    """a random lump resting on, pressed into or hanging over a random bumpy base, with random loads, materials and friction"""
    R=random.Random(seed); u=R.uniform; W=u(30,80); H=u(8,30); n=R.randint(2,6)
    xs=sorted([-W/2,W/2]+[u(-W/2*.85,W/2*.85) for _ in range(n)]); xs=[x for i,x in enumerate(xs) if i==0 or x-xs[i-1]>W/25]; bump=u(0,.12)*W
    top=[[x,-u(0,bump)] for x in xs]; base=[[-W/2,-H-bump],[W/2,-H-bump]]+top[::-1]
    prof=lambda x: float(np.interp(x,[q[0] for q in top],[q[1] for q in top]))
    w=u(.25,.7)*W; x0=u(-W/2*.9,W/2*.9-w); hh=u(5,25); k=R.randint(1,4); X=np.linspace(x0,x0+w,k+1); under=[[float(x),u(0,.08)*W] for x in X]; gap=min(z[1]-prof(z[0]) for z in under)
    for q in top:      # the real distance is smallest at a corner of either
        if x0<=q[0]<=x0+w: gap=min(gap,float(np.interp(q[0],[z[0] for z in under],[z[1] for z in under]))-q[1])
    d=R.choice([0.0,u(.005,.05)]); under=[[z[0],z[1]-gap+max(d,.002)] for z in under]; t=max(z[1] for z in under)+hh
    up=under+[[x0+w,t],[x0,t]]; h=W/u(14,26)
    sg=[('base' if i==0 else 'wall' if i in(1,len(base)-1) else 'top',[base[i],base[(i+1)%len(base)]],1,0) for i in range(len(base))]; m=len(under)
    sg+=[('und' if i<m-1 else 'side' if i in(m-1,len(up)-1) else 'load',[up[i],up[(i+1)%len(up)]],2,0) for i in range(len(up))]
    E1,E2=10**u(9.5,11.3),10**u(9.5,11.3); mu=R.choice([0,.1,.3,.6]); F=.0015*min(E1,E2)*w*1e-3*.01; big=R.random()<.4
    return job(sg,[('r1',mat(E=E1,nu=u(.1,.4))),('r2',mat(E=E2,nu=u(.1,.4)))],[dict(kind='fixed',edges=['base']),dict(kind='displacement',edges=['load'],uy=-(max(d,.002)+u(.0005,.003)*W),ux=R.choice([0,u(-.004,.004)*W]))],[],'strain',10.0,h,dict(structure=True,largeDeflection=big),contacts=[dict(id='k',edges=['top','und','side'],mu=mu)])

def rounded(seed, adapt=2):
    """The same lumps with every corner that may touch rounded. A sharp corner has no pressure of its own, so only these can be compared with other programs."""
    j = lump(seed); S = j["segs"]; W = max(p[0] for s in S for p in s["pts"]) - min(p[0] for s in S for p in s["pts"]); out = []; ends = {}; key = lambda p: (round(p[0], 6), round(p[1], 6)); on = [s for s in S if s["id"] in ("top", "und", "side")]
    L = lambda s: math.hypot(*(np.array(s["pts"][1]) - s["pts"][0]))
    for s in on: ends.setdefault((s["left"], *key(s["pts"][1])), [None, None])[0] = s; ends.setdefault((s["left"], *key(s["pts"][0])), [None, None])[1] = s
    for a, b in ends.values():
        if not a or not b or a["id"] == b["id"] == "side": continue
        d = min(.012 * W, .3 * L(a), .3 * L(b)); c = np.array(b["pts"][0]); p, q = (c + d * (np.array(z) - c) / np.hypot(*(np.array(z) - c)) for z in (a["pts"][0], b["pts"][1])); a["pts"][1] = p.tolist(); b["pts"][0] = q.tolist(); out.append(dict(id="und" if a["left"] == 2 else "top", pts=[p.tolist(), c.tolist(), q.tolist()], left=a["left"], right=0, h=d / 3))
    j["segs"] = S + out; j["mesh"]["adapt"] = adapt; return j
def check(j, secs=0):
    """Solves one and returns what went wrong, if anything, and a few numbers."""
    t = time.time(); late = lambda *a: (_ for _ in ()).throw(TimeoutError())
    if secs: signal.signal(signal.SIGALRM, late); signal.alarm(secs)
    try:
        for i, b in enumerate(j["bcs"]): b.setdefault("id", f"b{i}")
        o = engine.solve(j); r, C, b = o["run"], o["meta"]["contact"], o["meta"]["balance"]["force"]
    except TimeoutError: return f"over {secs} s", {}
    except engine.EngineError as e: return f"gave up: {e.msg}", {}
    except Exception as e: return f"crashed: {e!r}"[:160], {}
    finally: signal.alarm(0)
    u = max(np.nanmax(np.abs(r.arr["ux"])), np.nanmax(np.abs(r.arr["uy"]))) * 1e3; C = [q for q in C if not q.get("alone")]; A, B = np.array(b["applied"]), np.array(b["reaction"]); big = max(np.abs(A).max(), max((q["squeeze"] for q in C), default=0), 1e-6 * min(d["mat"]["E"] for d in j["domains"]) * u * j["thickness"] * 1e-6)      # the last one: where nothing touches there may be no force at all
    off = np.abs((A + B)[1 if j["mode"] == "axi" else 0:]).max() / big; mu = {q["id"]: q["mu"] for q in j["contacts"]}; rub = max((q["rub"] / (mu[q["id"]] * q["squeeze"]) for q in C if mu[q["id"]] and q["squeeze"] > 1e-9 * big), default=0.0)
    d = dict(sunk=max((q["sunk"] for q in C), default=0) / max(u, 1e-300), off=float(off), rub=float(rub), idle=r.contact.idle, seconds=time.time() - t, rounds=r.contact.rounds)
    return "doesn't balance" if off > max(1e-6, 5 * r.contact.idle) else "rubs harder than friction allows" if rub > 1.0001 else "", d
def one(q):
    seed, what, fine = q; j = dict(kinds=make, lumps=lump, rounded=rounded)[what](seed); j["mesh"]["h"] *= fine
    for s in j["segs"]: s["h"] = s["h"] and s["h"] * fine
    return seed, j.get("kind", "lump"), *check(j, 20)
if __name__ == "__main__":
    a, b = (int(v) for v in (sys.argv[1:3] or (0, 35))); what = sys.argv[3] if len(sys.argv) > 3 else "kinds"; fine = float((sys.argv[4:] or [1])[0]); bad = 0; n = {}; S = []
    with ProcessPoolExecutor(3) as ex:
        for seed, kind, wrong, d in ex.map(one, [(s, what, fine) for s in range(a, b)]):
            q = n.setdefault(kind, [0, 0]); q[0] += not wrong; q[1] += 1; bad += bool(wrong); S.append((d.get("sunk", 0), d.get("seconds", 20)))
            if wrong or d["sunk"] > .05 or d["seconds"] > 10: print(seed, kind, wrong or "fine", {k: float(f"{v:.3g}") for k, v in d.items()}, flush=True)
    print("solved:", ", ".join(f"{k} {p} of {q}" for k, (p, q) in sorted(n.items()))); print("middle time %.2f s, slowest %.1f s; sink in by more than 1%% of the movement on the drawn mesh: %d" % (sorted(q[1] for q in S)[len(S) // 2], max(q[1] for q in S), sum(q[0] > .01 for q in S))); print("problems:", bad); sys.exit(bad > 0)
