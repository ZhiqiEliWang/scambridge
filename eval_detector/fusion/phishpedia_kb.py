"""Phishpedia step: its brand -> legitimate-domain reference list, as JSON.

Downloads domain_map.pkl from the Phishpedia repository's setup.sh (github.com/lindsey98/Phishpedia) and converts it
without running pickled code: the file must hold plain dicts, lists and strings only.

    python -m eval_detector.fusion.phishpedia_kb
Writes data/phishpedia/domain_map.json (5,307 brands).
"""
import io
import json
import os
import pickle
import pickletools
import urllib.request

URL = "https://drive.usercontent.google.com/download?id=1qSdkSSoCYUkZMKs44Rup_1DPBxHnEKl1&export=download&confirm=t"
DIR = "data/phishpedia"
PKL = f"{DIR}/domain_map.pkl"
OUT = f"{DIR}/domain_map.json"


class PlainData(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"refusing to load {module}.{name}")


def main():
    os.makedirs(DIR, exist_ok=True)
    if not os.path.exists(PKL):
        urllib.request.urlretrieve(URL, PKL)
    data = open(PKL, "rb").read()
    risky = {op.name for op, _, _ in pickletools.genops(data)
             if op.name in ("GLOBAL", "STACK_GLOBAL", "REDUCE", "INST", "OBJ", "NEWOBJ", "NEWOBJ_EX", "BUILD")}
    assert not risky, f"domain_map.pkl contains code-bearing opcodes: {risky}"
    mapping = PlainData(io.BytesIO(data)).load()
    out = {brand: sorted([d] if isinstance(d, str) else d) for brand, d in mapping.items()}
    with open(OUT, "w") as f:
        json.dump(out, f, indent=0)
    print(f"wrote {len(out)} brands, {sum(len(v) for v in out.values())} domains to {OUT}")


if __name__ == "__main__":
    main()
