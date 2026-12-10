"""Inference-only parts of models/llm_geocoder.py, copied verbatim (prompt, answer parsing)."""
import re

from .geo import digipin_decode, geohash_decode

SYSTEM = {"digipin": "You are a geocoder for Hyderabad, India. Reply with the DIGIPIN code of the address and nothing else, or NONE if the text is not an address.",
          "geohash": "You are a geocoder for Hyderabad, India. Reply with the 8-character geohash of the address and nothing else, or NONE if the text is not an address.",
          "coords": "You are a geocoder for Hyderabad, India. Reply with the latitude and longitude of the address as two decimal numbers and nothing else, or NONE if the text is not an address."}


def decode_target(text, fmt="digipin"):
    """Model output -> (lat, lon), or None if it is not a usable code. A valid prefix still gives a (coarser) point."""
    text = (text or "").strip().split("\n")[0]
    try:
        if fmt == "digipin":                               # must START with a well-formed code; stray letters do not count
            m = re.match(r"\s*([FCJKLMPT2-9]{3})-?([FCJKLMPT2-9]{3})-?([FCJKLMPT2-9]{0,4})", text.upper())
            return digipin_decode("".join(m.groups())) if m else None
        if fmt == "geohash":
            m = re.match(r"\s*([0-9b-hjkmnp-z]{5,8})(?![a-z0-9])", text.lower())
            return geohash_decode(m.group(1)) if m else None
        m = re.findall(r"-?\d+\.\d+", text)
        if len(m) >= 2:
            lat, lon = float(m[0]), float(m[1])
            return (lat, lon) if 6 < lat < 38 and 68 < lon < 98 else None
    except Exception:
        return None
    return None


def build_prompt(tok, address, fmt="digipin", context=None):
    user = f"Address: {address}"
    if context:                     # v2 hints come with their own labels; v1 context is a bare list of places
        labelled = context.startswith(("Known places:", "Pincode", "Similar past addresses:"))
        user += "\n" + context if labelled else f"\nKnown places: {context}"
    msgs = [{"role": "system", "content": SYSTEM[fmt]}, {"role": "user", "content": user}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
