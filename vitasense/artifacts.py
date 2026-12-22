"""Portable, non-pickle research-model artifact and strict inference."""
import json
import math
from collections import Counter
from pathlib import Path

from . import __version__
from .calibration import probabilities,entropy
from .cv import load_training
from .final_eval import canonical,sha,verify_protocol
from .models import MixedNaiveBayes
from .schema import CATEGORIES,LABELS,TIERS,TARGET

NOTICE="Educational dataset-label research only. Not a medical diagnosis, clinical risk estimate, or treatment recommendation."


def build_artifact(processed,protocol_path):
    rows,hashes=load_training(processed)
    protocol=verify_protocol(protocol_path,hashes)
    if protocol["family"]!="mixed_nb":
        raise ValueError("portable v0.6 serialization supports Mixed Naive Bayes only")
    features=tuple(protocol["features"])
    model=MixedNaiveBayes(features,**protocol["selected_params"])
    model.fit([{k:r[k] for k in features} for r in rows],[r[TARGET] for r in rows])
    categorical=sorted(model.categorical)
    state={
        "classes":model.classes,
        "counts":dict(model.counts),
        "priors":model.prior,
        "vocab":{k:sorted(model.vocab[k]) for k in categorical},
        "categorical_counts":{c:{k:[[v,n] for v,n in sorted(model.cat_stats[c,k].items())]
                                 for k in categorical} for c in model.classes},
        "numeric_stats":{c:{k:list(model.stats[c,k]) for k in features if k not in categorical}
                         for c in model.classes},
    }
    schema={}
    for k in features:
        if k in CATEGORIES:
            schema[k]={"type":"string","allowed":list(CATEGORIES[k])}
        elif k.startswith("has_"):
            schema[k]={"type":"integer","allowed":[0,1]}
        else:
            schema[k]={"type":"integer" if k=="age" else "number",
                       "min_observed":min(r[k] for r in rows),"max_observed":max(r[k] for r in rows)}
    body={"artifact_schema_version":1,"project_version":__version__,"family":"mixed_nb",
          "tier":protocol["tier"],"features":list(features),"class_order":list(LABELS),
          "params":protocol["selected_params"],"temperature":protocol["temperature"],
          "protocol_id":protocol["protocol_id"],"training_rows":len(rows),
          **hashes,"holdout_evaluated":False,"status":"provisional_research_candidate",
          "input_schema":schema,"state":state,"notice":NOTICE}
    return {"artifact_id":sha(canonical(body)),**body}


def restore_model(doc):
    body={k:v for k,v in doc.items() if k!="artifact_id"}
    if doc.get("artifact_id")!=sha(canonical(body)):
        raise ValueError("artifact integrity mismatch")
    if (doc.get("artifact_schema_version")!=1 or doc.get("family")!="mixed_nb"
        or doc.get("class_order")!=list(LABELS) or doc.get("holdout_evaluated") is not False
        or doc.get("status")!="provisional_research_candidate"
        or doc.get("notice")!=NOTICE):
        raise ValueError("unsupported artifact contract")
    features=doc["features"]
    if features!=list(TIERS[doc["tier"]]) or set(doc["input_schema"])!=set(features):
        raise ValueError("invalid artifact feature contract")
    if not math.isfinite(doc["temperature"]) or doc["temperature"]<=0:
        raise ValueError("invalid calibration temperature")
    model=MixedNaiveBayes(features,**doc["params"])
    state=doc["state"]
    model.classes=state["classes"]
    if model.classes!=list(LABELS):
        raise ValueError("invalid learned class order")
    model.counts=Counter(state["counts"])
    model.prior=state["priors"]
    if set(model.counts)!=set(LABELS) or set(model.prior)!=set(LABELS) or sum(model.counts.values())!=doc["training_rows"]:
        raise ValueError("invalid learned class counts")
    if any(not isinstance(v,int) or v<=0 for v in model.counts.values()) or any(
        not math.isfinite(v) or v<=0 for v in model.prior.values()) or not math.isclose(sum(model.prior.values()),1.0):
        raise ValueError("invalid learned priors")
    model.categorical={k for k in features if k in CATEGORIES or k.startswith("has_")}
    if set(state["vocab"])!=model.categorical:
        raise ValueError("invalid learned categorical vocabulary")
    model.vocab={k:set(v) for k,v in state["vocab"].items()}
    model.stats={}
    model.cat_stats={}
    for c in model.classes:
        if set(state["categorical_counts"][c])!=model.categorical or set(state["numeric_stats"][c])!=set(features)-model.categorical:
            raise ValueError("invalid learned feature state")
        for k,pairs in state["categorical_counts"][c].items():
            counts=Counter(dict(pairs))
            if set(counts)-model.vocab[k] or sum(counts.values())!=model.counts[c] or any(
                not isinstance(v,int) or v<=0 for v in counts.values()):
                raise ValueError("invalid categorical counts")
            model.cat_stats[c,k]=counts
        for k,(mu,var) in state["numeric_stats"][c].items():
            if not math.isfinite(mu) or not math.isfinite(var) or var<=0:
                raise ValueError("invalid numeric distribution")
            model.stats[c,k]=(mu,var)
    # Validate schema against known source contract.
    for k,spec in doc["input_schema"].items():
        if k in CATEGORIES and spec!={"type":"string","allowed":list(CATEGORIES[k])}:
            raise ValueError("invalid categorical schema")
        if k.startswith("has_") and spec!={"type":"integer","allowed":[0,1]}:
            raise ValueError("invalid binary schema")
        if k not in CATEGORIES and not k.startswith("has_"):
            lo,hi=spec["min_observed"],spec["max_observed"]
            if spec["type"]!=("integer" if k=="age" else "number") or not all(map(math.isfinite,(lo,hi))) or lo>hi:
                raise ValueError("invalid numeric schema")
    return model


def read_artifact(path):
    doc=json.loads(Path(path).read_text(encoding="utf-8"))
    model=restore_model(doc)
    return ResearchModel(doc,model)


class ResearchModel:
    def __init__(self,doc,model):
        self.doc=doc
        self.model=model

    @property
    def info(self):
        keys=("artifact_id","project_version","family","tier","training_rows","class_order","protocol_id","status","holdout_evaluated","notice")
        return {k:self.doc[k] for k in keys}

    def example(self):
        result={}
        for k,spec in self.doc["input_schema"].items():
            if "allowed" in spec:
                result[k]=spec["allowed"][0]
            else:
                value=(spec["min_observed"]+spec["max_observed"])/2
                result[k]=round(value) if spec["type"]=="integer" else round(value,3)
        return result

    def validate(self,features):
        if not isinstance(features,dict) or any(not isinstance(k,str) for k in features):
            raise ValueError("features must be an object")
        schema=self.doc["input_schema"]
        missing=set(schema)-set(features)
        extra=set(features)-set(schema)
        if missing or extra:
            raise ValueError(f"missing fields: {sorted(missing)}; extra fields: {sorted(extra)}")
        for k,v in features.items():
            spec=schema[k]
            typ=spec["type"]
            if typ=="string":
                if not isinstance(v,str) or v not in spec["allowed"]:
                    raise ValueError(f"{k}: not an allowed category")
            elif typ=="integer":
                if type(v) is not int:
                    raise ValueError(f"{k}: expected integer")
            elif type(v) not in (float,int) or (type(v) is float and not math.isfinite(v)):
                raise ValueError(f"{k}: expected finite number")
            if typ!="string":
                if "allowed" in spec and v not in spec["allowed"]:
                    raise ValueError(f"{k}: expected binary integer")
                if "min_observed" in spec and not spec["min_observed"]<=v<=spec["max_observed"]:
                    raise ValueError(f"{k}: outside observed training range")
        return {k:features[k] for k in self.doc["features"]}

    def predict(self,features):
        x=self.validate(features)
        scores=self.model.log_scores([x])[0]
        p=probabilities(scores,self.doc["temperature"])
        order=sorted(range(len(scores)),key=lambda j:(-scores[j],j))
        top,runner=(self.model.classes[i] for i in order[:2])
        explanation=self.model.explain_pair(x,top,runner)
        return {"artifact_id":self.doc["artifact_id"],"status":"educational_model_output",
                "predicted_dataset_label":top,"runner_up_label":runner,
                "dataset_label_probabilities":dict(zip(self.model.classes,p)),
                "max_probability":max(p),"entropy_nats":entropy(p),
                "low_confidence_research_flag":max(p)<0.6,
                "explanation":explanation,"notice":NOTICE}

