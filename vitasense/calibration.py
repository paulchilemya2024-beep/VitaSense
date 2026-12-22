"""Multiclass calibration metrics and temperature fitting, no dependencies."""
import math
from .schema import LABELS

TEMPERATURES = (0.25,0.5,0.75,1.0,1.25,1.5,2.0,3.0,4.0,8.0,16.0,32.0,64.0)

def probabilities(scores, temperature=1.0):
    if not scores or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    if any(not math.isfinite(v) for v in scores):
        raise ValueError("log scores must be finite")
    # Subtract max BEFORE dividing to avoid numerical overflow.
    high=max(scores)
    e=[math.exp((v-high)/temperature) for v in scores]
    total=sum(e)
    return [v/total for v in e]


def log_loss(y, probs, labels=LABELS):
    if not y or len(y)!=len(probs):
        raise ValueError("equal nonempty input required")
    idx={v:i for i,v in enumerate(labels)}
    return -sum(math.log(max(p[idx[c]],1e-15)) for c,p in zip(y,probs))/len(y)


def fit_temperature(logits,y,labels=LABELS):
    if not y or len(logits)!=len(y):
        raise ValueError("nonempty aligned calibration data required")
    losses=[(log_loss(y,[probabilities(s,t) for s in logits],labels),t) for t in TEMPERATURES]
    loss,t=min(losses,key=lambda item:(item[0],abs(math.log(item[1]))))
    return {"temperature":t,"calibration_log_loss":loss,
            "uncalibrated_log_loss":next(v for v,temp in losses if temp==1.0),
            "candidate_losses":[{"temperature":temp,"log_loss":v} for v,temp in losses]}


def entropy(probs):
    return -sum(p*math.log(p) for p in probs if p>0)


def calibration_metrics(y,probs,labels=LABELS,bins=10):
    if not y or len(y)!=len(probs) or bins<2:
        raise ValueError("nonempty aligned probabilities and at least 2 bins required")
    idx={v:i for i,v in enumerate(labels)}
    if any(len(p)!=len(labels) or any(not math.isfinite(v) or not 0<=v<=1 for v in p)
           or not math.isclose(sum(p),1.0,abs_tol=1e-8) for p in probs):
        raise ValueError("invalid probability vector")
    bucket=[[] for _ in range(bins)]
    brier=0.0
    for c,p in zip(y,probs):
        pred=max(range(len(labels)),key=lambda i:(p[i],-i))
        conf=p[pred]
        bucket[min(int(conf*bins),bins-1)].append((conf,int(labels[pred]==c)))
        brier += sum((v-int(i==idx[c]))**2 for i,v in enumerate(p))
    reliability=[]
    ece=0.0
    for i,items in enumerate(bucket):
        n=len(items)
        confidence=sum(a for a,_ in items)/n if n else None
        accuracy=sum(b for _,b in items)/n if n else None
        if n:
            ece += n/len(y)*abs(confidence-accuracy)
        reliability.append({"lower":i/bins,"upper":(i+1)/bins,"count":n,
                            "mean_confidence":confidence,"accuracy":accuracy})
    return {"multiclass_log_loss":log_loss(y,probs,labels),
            "multiclass_brier_sum":brier/len(y),"top_label_ece":ece,
            "reliability_bins":reliability}


def coverage_curve(y,probs,labels=LABELS,thresholds=(0.0,0.4,0.6,0.8,0.9,0.95)):
    rows=[]
    for threshold in thresholds:
        accepted=[]
        for c,p in zip(y,probs):
            i=max(range(len(labels)),key=lambda j:(p[j],-j))
            if p[i]>=threshold:
                accepted.append(labels[i]==c)
        rows.append({"threshold":threshold,"accepted":len(accepted),
                     "coverage":len(accepted)/len(y),
                     "accepted_accuracy":sum(accepted)/len(accepted) if accepted else None})
    return rows
