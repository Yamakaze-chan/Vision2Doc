"""V25 same-model, conservative technical OCR consensus.

Every alternate is an actual reading by the existing VietOCR predictor.
No alternate engine, character synthesis, dictionary or model change.
"""
from __future__ import annotations
import math
import re
import unicodedata

TECH = re.compile(r"\d|[?°±−–—×÷≤≥≠%‰µΩ€₫$]")

def technical(text):
    return bool(TECH.search(text or ""))

def valid_probability(value):
    return isinstance(value, (int, float)) and math.isfinite(value) and 0 <= value <= 1

def comparison_text(text):
    return " ".join(unicodedata.normalize("NFC", str(text or "")).split())

def choose_verified(base, candidates, base_probability=None):
    """Allow one observed technical-character substitution only.

    All three distinct preprocessing views must agree. A low confidence
    baseline is required; correlated readings are not ground truth.
    Other words, digit count, whitespace structure and character count
    cannot be changed by this verification stage.
    """
    if not valid_probability(base_probability):
        return base, "confidence_unavailable"
    if base_probability > .72:
        return base, "retain_confident_baseline"
    if len(candidates) != 3:
        return base, "insufficient_views"
    if any(not t or not valid_probability(p) or p < .85 or p < base_probability + .12 for t,p in candidates):
        return base, "uncertain_views"
    values = [comparison_text(t) for t,p in candidates]
    if len(set(values)) != 1:
        return base, "disagreement"
    original = comparison_text(base)
    candidate = values[0]
    if original == candidate:
        return base, "agreement"
    # Compare tokens without altering original whitespace or prose.
    matches = list(re.finditer(r"\S+", base))
    before = [unicodedata.normalize("NFC", m.group()) for m in matches]
    after = candidate.split()
    if len(before) != len(after):
        return base, "token_count_changed"
    changed = [i for i,(a,b) in enumerate(zip(before,after)) if a!=b]
    if len(changed) != 1:
        return base, "multiple_tokens_changed"
    i = changed[0]
    a,b = before[i],after[i]
    if not (technical(a) and technical(b)) or len(a)!=len(b):
        return base, "unsafe_token_change"
    diff = [(x,y) for x,y in zip(a,b) if x!=y]
    if len(diff) != 1:
        return base, "multiple_characters_changed"
    x,y = diff[0]
    # Do not modify alphabetic prose, even on unanimous model output. Only
    # digit-digit or punctuation/symbol substitutions are eligible.
    if not ((x.isdecimal() and y.isdecimal()) or
            (unicodedata.category(x)[0] in "PS" and unicodedata.category(y)[0] in "PS")):
        return base, "unsafe_character_change"
    m=matches[i]
    return base[:m.start()] + b + base[m.end():], "same_model_consensus"

class OCRReliability:
    def __init__(self):
        self.events=[]

    def reset(self):
        self.events=[]

    def verify(self, crop, base, retry=None, bbox=None, base_probability=None):
        if crop is None or not crop.size or not technical(base):
            return base
        event={"bbox":list(map(int,bbox)) if bbox is not None else None,
               "original":base,"original_confidence":base_probability if valid_probability(base_probability) else None,
               "candidates":[],"chosen":base,"decision":"confidence_unavailable"}
        try:
            if valid_probability(base_probability) and base_probability <= .72 and retry is not None:
                readings=list(retry())
                event["candidates"]=[{"text":t,"confidence":p if valid_probability(p) else None} for t,p in readings]
                chosen,reason=choose_verified(base,readings,base_probability)
                event.update(chosen=chosen,decision=reason)
            elif valid_probability(base_probability):
                event["decision"]="retain_confident_baseline"
        except Exception as exc:
            event["decision"]="verification_error"
            event["error"]=type(exc).__name__
        self.events.append(event)
        return event["chosen"]
