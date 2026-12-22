"""Aggregate subgroup checks and error counts; no causal or clinical claims."""
from collections import defaultdict
from .schema import LABELS
from .metrics import evaluate

def age_band(age):
    return "18-34" if age<35 else "35-54" if age<55 else "55+"

def subgroup_metrics(rows,y,pred,min_group=30,min_class=10):
    if min_group<1 or min_class<1:
        raise ValueError("minimum support must be positive")
    result=[]
    for field in ("gender","income_level","diet_type","age_band"):
        groups=defaultdict(list)
        for i,row in enumerate(rows):
            key=age_band(row["age"]) if field=="age_band" else row[field]
            groups[key].append(i)
        for key,indices in sorted(groups.items()):
            n=len(indices)
            entry={"field":field,"group":key,"support":n,"suppressed":n<min_group}
            if n>=min_group:
                true=[y[i] for i in indices]
                prediction=[pred[i] for i in indices]
                metric=evaluate(true,prediction)
                entry["accuracy"]=metric["accuracy"]
                # Report per-class recall only with enough actual positives.
                entry["per_class_recall"]={c:{
                    "support":m["support"],
                    "recall":m["recall"] if m["support"]>=min_class else None
                } for c,m in metric["per_class"].items()}
                # Macro recall only when every class has sufficient support.
                entry["balanced_accuracy"]=metric["balanced_accuracy"] if all(
                    m["support"]>=min_class for m in metric["per_class"].values()) else None
            result.append(entry)
    return result

def error_pairs(metric):
    labels=metric["class_order"]
    matrix=metric["confusion_matrix"]
    entries=[{"actual":a,"prediction":b,"count":matrix[i][j]}
             for i,a in enumerate(labels) for j,b in enumerate(labels) if i!=j and matrix[i][j]]
    return sorted(entries,key=lambda x:(-x["count"],x["actual"],x["prediction"]))
