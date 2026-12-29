"""
grounding.py - a safety net applied AFTER the model answers.

A value is kept only if it is really written in the message: dates must appear as full dates with a year, numbers and
IDs must appear in the text, names must appear in the text. Anything else is set to null and reported.
This catches invented dates, invented years and numbers copied from the wrong place.
"""
from metrics import date_in_doc, _in_doc


def is_supported(value, desc: str, text: str) -> bool:
    if value is None or desc.startswith("one of"):          # enums (debited/credited) are inferred, not copied
        return True
    if "date" in desc:
        return date_in_doc(value, text)
    nocomma = text.replace(",", "")
    items = value if isinstance(value, list) else [value]
    return all(_in_doc(it, text, nocomma) for it in items)


def ground(pred: dict, schema: dict, text: str):
    """Returns (clean_dict_in_schema_order, removed_dict)."""
    clean, removed = {}, {}
    for field, desc in schema.items():
        v = (pred or {}).get(field)
        if v is not None and not is_supported(v, desc, text):
            removed[field] = v; clean[field] = None
        else:
            clean[field] = v
    return clean, removed
