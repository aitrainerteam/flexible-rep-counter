"""Post-freeze challenge. The trajectories and their labels do not depend on the detector."""
import sys
assert sys._contador_offline
import random,math,json,hashlib,statistics
from experiments.mirror_scenarios import (
    AngleSample,AngleRepCounterSession,experimental_session,POLICIES,
    Scenario,SCENARIOS,frames,timeline,match_events
)
def trials(seed):
    r=random.Random(seed)
    n=r.choice([14,16,18])
    tempo=tuple(r.randint(780,1900) for _ in range(n+8))
    delay=r.randrange(0,211)
    early=r.randint(4,7)
    yield Scenario("bilateral","B"*n,tempo,delay_ms=delay)
    yield Scenario("unilateral","L"*n,tempo)
    yield Scenario("crossing","L"*(early-2)+"B"*(n-early-2)+"R"*4,tempo,delay_ms=delay)
    yield Scenario("paused","L"*early+"...."+"R"*(n-early),tempo)
    yield Scenario("alternating","LR"*(n//2),tempo)
    yield Scenario("repeated","LLLRRRRLLLLRRRLLLL",tempo)
    yield Scenario("missing","L"*7+"R"*(n-7),(1000,)*7+tempo,visibility="unknown")
    yield Scenario("predicted","L"*7+"R"*(n-7),(1000,)*7+tempo,visibility="drift")
    yield Scenario("interruption","B"*early+"L"*(n-early),tempo,visibility="gap",loss=True)
    yield Scenario("rest","."*12,tempo)
def build(seed,case,rate,joint,inverted):
    r=random.Random(f"branch-5d5bafc/{seed}/{rate}/{case.name}")
    samples=[]
    for i,t,m in frames(case,rate,joint=joint,mirror=inverted):
        if r.random()<0.047:continue
        t+=r.uniform(-0.14,0.14)*1000/rate if i else 0
        x={}
        for key,v in m.items():
            if v.value is None:x[key]=v
            else:x[key]=AngleSample(v.value+r.gauss(0,1.35),v.evidence)
        samples.append((i,t,x))
    assert all(a[1]<b[1] for a,b in zip(samples,samples[1:]))
    return samples
def lane(case,inverted):
    switch={"L":"R","R":"L","B":"B"}
    return [(switch[k] if inverted else k,(a+b)/2,b) for k,a,b in timeline(case) if k!="."]
def match_lane(labels,events):
    """Same nonoverlapping time windows as match_events, with a side check when prescribed."""
    units=[(time,key[0].upper()) for i,time,delta,key in events for _ in range(delta)]
    hit=0
    right=0
    for i,(kind,bottom,standing) in enumerate(labels):
        deadline=labels[i+1][1]-250 if i+1<len(labels) else math.inf
        sides=[side for ms,side in units if bottom-250<=ms<deadline and ms<=standing+2000]
        if sides and kind!="B":
            hit+=1
            right+=kind in sides
    return hit,right
def aligned(labels,events,check_role=False,tol=750):
    """Independent window centered on prescribed return. Max-cardinality ordered assignment."""
    units=[(time,key[0].upper()) for _,time,delta,key in events for _ in range(delta)]
    prev=[0]*(len(units)+1)
    for kind,bottom,standing in labels:
        cur=[0]
        for j,(ms,side) in enumerate(units):
            match=abs(ms-standing)<=tol and (not check_role or kind in ("B",side))
            cur.append(max(cur[-1],prev[j+1],prev[j]+int(match)))
        prev=cur
    return prev[-1]
def run(case,samples,policy,labels):
    engine=AngleRepCounterSession() if policy=="default" else experimental_session(policy)
    old=0
    events=[]
    changes=0
    leader=None
    for i,t,m in samples:
        x=engine.process_frame(m,t,frame_id=str(i))
        assert x.reps>=old
        if leader and leader!=x.tracked_joint:changes+=1
        leader=x.tracked_joint
        if x.reps>old:events.append((i,round(t,4),x.reps-old,leader))
        old=x.reps
    main=match_events([(b,s) for _,b,s in labels],events)
    lane_total,lane_right=match_lane(labels,events)
    return dict(policy=policy,total=old,truth=len(labels),tp=main["tp"],fp=main["fp"],fn=main["fn"],
                switches=changes,peak=max([e[2] for e in events]+[0]),jumps=sum(e[2]>1 for e in events),
                first=events[0][1] if events else None,slot_total=lane_total,slot_ok=lane_right,
                tp750=aligned(labels,events),tp750side=aligned(labels,events,True),
                tp500=aligned(labels,events,tol=500),latency_ms=main["latency_ms"],events=events)
def main():
    start=int(sys.argv[1])
    stop=int(sys.argv[2])
    results=[]
    for idx in range(start,stop):
        seed=2026121600+idx
        joint=("knee","hip","shoulder","elbow")[idx%4]
        inverted=bool((idx//4)%2)
        for rate in (15,30):
            for case in trials(seed):
                samples=build(seed,case,rate,joint,inverted)
                labels=lane(case,inverted)
                rows=[run(case,samples,p,labels) for p in POLICIES]
                results.append(dict(seed=seed,case=case.name,rate=rate,joint=joint,mirror=inverted,delay=case.delay_ms,
                    schedule=case.schedule,periods=case.periods_ms,frames=len(samples),rows=rows))
    print(json.dumps(results,separators=(',',':'),allow_nan=False))
if __name__=="__main__":main()
