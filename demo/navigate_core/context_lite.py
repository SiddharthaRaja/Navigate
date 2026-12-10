"""name_key, copied unchanged from bench/context.py (the rest of that module needs geopandas, which the demo does not)."""
import re


def name_key(s):
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip() if isinstance(s, str) else ""
