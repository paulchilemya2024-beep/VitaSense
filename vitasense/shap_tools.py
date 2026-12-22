"""Optional model-agnostic permutation SHAP for outer-fold sample predictions."""
import random
from .calibration import probabilities
from .schema import CATEGORIES

def shap_fold(model,features,training,validation,temperature,seed,background_size=12,sample_size=2):
    """Encode static schema categories for a numeric masker; decode before prediction."""
    try:
        import numpy as np
        import shap
    except ImportError as exc:
        raise RuntimeError("Install requirements-explain.txt for optional SHAP") from exc
    if background_size<1 or sample_size<1:
        raise ValueError("SHAP sampling bounds must be positive")
    rng=random.Random(seed)
    background=rng.sample(training,min(background_size,len(training)))
    sample=rng.sample(validation,min(sample_size,len(validation)))
    def encode(rows):
        return np.array([[CATEGORIES[k].index(r[k]) if k in CATEGORIES else r[k]
                          for k in features] for r in rows],dtype=float)
    def decode(matrix):
        return [{k:CATEGORIES[k][int(v)] if k in CATEGORIES else float(v)
                 for k,v in zip(features,row)} for row in np.atleast_2d(matrix)]
    def prediction(matrix):
        return np.array([probabilities(s,temperature) for s in model.log_scores(decode(matrix))])
    explainer=shap.Explainer(prediction,encode(background),algorithm="permutation",
                            feature_names=list(features),output_names=list(model.classes),seed=seed)
    explanations=explainer(encode(sample),max_evals=2*len(features)+1,silent=True)
    vals=np.asarray(explanations.values)
    bases=np.asarray(explanations.base_values)
    preds=prediction(encode(sample))
    if vals.shape!=(len(sample),len(features),len(model.classes)):
        raise RuntimeError(f"unexpected SHAP shape {vals.shape}")
    result=[]
    for i,row in enumerate(sample):
        c=int(np.argmax(preds[i]))
        attr={k:float(vals[i,j,c]) for j,k in enumerate(features)}
        base=float(bases[i,c])
        result.append({"predicted_class":model.classes[c],"base_probability":base,
                       "probability":float(preds[i,c]),"feature_shap":attr,
                       "additivity_residual":float(preds[i,c])-base-sum(attr.values())})
    return result
