"""Build the distillation-ablation training sets in LLaMA-Factory sharegpt format.

    python -m eval_detector.ablation.build_datasets [--teacher-dir DIR] [--out DIR]

Builds, from the paper's training data (data/download_training_data.sh) and the teacher runs of teacher.py:
  in domain (PsyScam train):          c1, c2, c4, c5, c6, c8, and c3, c7 from the teacher runs generic, norules
  held out (PsyScam + Romance train): loo_c1, loo_c2, loo_c4 to loo_c8 (loo_c7 also needs the norules_romance run)
Writes <out>/ablation_<cond>.json, a matching ids file, and dataset_info.json.
"""
import argparse
import json
import os

from data import WITH_ROMANCE
from eval_detector.ablation.prompts import CONDITIONS, PT_KEYS

ROOT = "data/fine_tuning_data"
OUT = f"{ROOT}/ablation"
TEACHER_DIR = f"{OUT}/teacher"
TRAIN = "data/eval_datasets/psyscam_hybrid_1458/train.jsonl"
C8_RECORDS = f"{ROOT}/distillation_sft_mixture_v1/v1_mixture_psyscam.json"
C8_IDS = f"{ROOT}/distillation_sft_mixture_v1/psyscam/v1_mixture_psyscam/ids.json"
C6_RECORDS = f"{ROOT}/distillation_sft_mixture_v1_no_filter/v1_mixture_psyscam.json"
# held out (EPhishLLM): train on PsyScam + Romance, as the paper's qwen3_*_psyscam_romance
ROMANCE_TRAIN = "data/eval_datasets/romance_scams_1000/train.jsonl"
ROMANCE_C8_RECORDS = f"{ROOT}/distillation_sft_mixture_v1/v1_mixture_romance.json"
ROMANCE_C8_IDS = f"{ROOT}/distillation_sft_mixture_v1/romance/v1_mixture_romance/ids.json"
ROMANCE_C6_RECORDS = f"{ROOT}/distillation_sft_mixture_v1_no_filter/v1_mixture_romance.json"


def record(system, message, answer):
    return {"messages": [
        {"role": "system", "content": system},
        {"role": "user", "content": f"Message: {message}"},
        {"role": "assistant", "content": answer},
    ]}


def split_target(assistant):
    """'<think>trace</think>{json}' -> (trace, json string)."""
    assert assistant.startswith("<think>") and "</think>" in assistant
    trace, answer = assistant[len("<think>"):].split("</think>", 1)
    return trace, answer.strip()


def load_train():
    rows = [json.loads(line) for line in open(TRAIN)]
    return {r["id"]: r for r in rows}, [r["id"] for r in rows]


def save(out, cond, records, ids):
    os.makedirs(out, exist_ok=True)
    with open(f"{out}/ablation_{cond}.json", "w") as f:
        json.dump(records, f, ensure_ascii=False, indent=1)
    with open(f"{out}/ablation_{cond}.ids.json", "w") as f:
        json.dump(ids, f)
    n_scam = sum(json.loads(split_answer(r))["scam"] == 1 for r in records)
    print(f"ablation_{cond}: {len(records)} records ({n_scam} scam / {len(records) - n_scam} benign)")


def split_answer(rec):
    content = rec["messages"][2]["content"]
    return split_target(content)[1] if content.startswith("<think>") else content


def write_dataset_info(out):
    info = {}
    for name in sorted(f[:-5] for f in os.listdir(out) if f.startswith("ablation_") and f.endswith(".json")
                       and ".ids" not in f):
        info[name] = {
            "file_name": f"{name}.json",
            "formatting": "sharegpt",
            "columns": {"messages": "messages"},
            "tags": {"role_tag": "role", "content_tag": "content", "user_tag": "user",
                     "assistant_tag": "assistant", "system_tag": "system"},
        }
    with open(f"{out}/dataset_info.json", "w") as f:
        json.dump(info, f, indent=1)
    print("dataset_info:", sorted(info))


def build_existing(out):
    train, order = load_train()
    c8 = json.load(open(C8_RECORDS))
    c8_ids = json.load(open(C8_IDS))
    assert len(c8) == len(c8_ids)
    for rec, i in zip(c8, c8_ids):  # same messages as the train split, in id order
        assert rec["messages"][1]["content"] == f"Message: {train[i]['message']}"
        assert rec["messages"][0]["content"] == CONDITIONS["c8"][0]

    simple = CONDITIONS["c1"][0]
    save(out, "c1", [record(simple, train[i]["message"], json.dumps({"scam": int(train[i]["label"])})) for i in order], order)
    save(out, "c2", [record(simple, train[i]["message"], json.dumps({"scam": int(train[i]["label"])})) for i in c8_ids], c8_ids)

    c4, c5 = [], []
    for rec, i in zip(c8, c8_ids):
        _, answer = split_target(rec["messages"][2]["content"])
        obj = json.loads(answer)
        assert obj["scam"] == int(train[i]["label"])  # filtered: teacher label equals gold
        pts = [k.replace("_", " ") for k in PT_KEYS if obj["features"].get(k, "").strip()]
        c4.append(record(CONDITIONS["c4"][0], train[i]["message"], json.dumps({"pts": pts, "scam": obj["scam"]})))
        c5.append(record(CONDITIONS["c5"][0], train[i]["message"], answer))
    save(out, "c4", c4, c8_ids)
    save(out, "c5", c5, c8_ids)
    save(out, "c8", c8, c8_ids)

    c6 = json.load(open(C6_RECORDS))
    assert len(c6) == len(order)
    by_msg = {f"Message: {train[i]['message']}": i for i in order}
    c6_ids = [by_msg[r["messages"][1]["content"]] for r in c6]
    save(out, "c6", c6, c6_ids)


def build_from_teacher(out, teacher_dir):
    """C3, C7: keep teacher outputs whose label equals gold, as the paper's filter does."""
    train, _ = load_train()
    for run, cond in (("generic", "c3"), ("norules", "c7")):
        path = f"{teacher_dir}/{run}.jsonl"
        if not os.path.exists(path):
            print(f"skip {cond}: {path} missing")
            continue
        rows = [json.loads(line) for line in open(path)]
        system = CONDITIONS[cond][0]
        records, ids, n_err = [], [], 0
        for r in sorted(rows, key=lambda r: r["id"]):
            if r["error"] or not r.get("thinking"):
                n_err += 1
                continue
            if int(r["parsed"]["scam"]) != int(train[r["id"]]["label"]):
                continue
            records.append(record(system, train[r["id"]]["message"], f"<think>{r['thinking']}</think>{r['raw_output']}"))
            ids.append(r["id"])
        acc = sum((not r["error"]) and int(r["parsed"]["scam"]) == int(train[r["id"]]["label"]) for r in rows) / len(rows)
        print(f"{cond} from {run}: {len(rows)} teacher rows, accuracy {acc:.3f}, {n_err} errors/no trace")
        save(out, cond, records, ids)


def build_loo(out, teacher_dir):
    """loo_c1, loo_c2, loo_c4 to loo_c8: the PsyScam training set of each condition plus its Romance counterpart."""
    rom = {json.loads(line)["id"]: json.loads(line) for line in open(ROMANCE_TRAIN)}
    rom_order = list(rom)
    rom_c8 = json.load(open(ROMANCE_C8_RECORDS))
    rom_c8_ids = json.load(open(ROMANCE_C8_IDS))
    for rec, i in zip(rom_c8, rom_c8_ids):
        assert rec["messages"][1]["content"] == f"Message: {rom[i]['message']}"

    def psy(cond):
        return json.load(open(f"{out}/ablation_{cond}.json")), json.load(open(f"{out}/ablation_{cond}.ids.json"))

    simple = CONDITIONS["c1"][0]

    def vanilla(ids):
        return [record(simple, rom[i]["message"], json.dumps({"scam": int(rom[i]["label"])})) for i in ids]

    for cond, rom_records, rom_ids in (("c1", vanilla(rom_order), rom_order), ("c2", vanilla(rom_c8_ids), rom_c8_ids),
                                       ("c8", rom_c8, rom_c8_ids)):
        p_records, p_ids = psy(cond)
        save(out, f"loo_{cond}", p_records + rom_records, [f"psyscam:{i}" for i in p_ids] + [f"romance:{i}" for i in rom_ids])

    # C4 (PT labels only) and C5 (spans only): the same transformation of Romance's C8 records as for PsyScam
    rom_c4, rom_c5 = [], []
    for rec, i in zip(rom_c8, rom_c8_ids):
        _, answer = split_target(rec["messages"][2]["content"])
        obj = json.loads(answer)
        pts = [k.replace("_", " ") for k in PT_KEYS if obj["features"].get(k, "").strip()]
        rom_c4.append(record(CONDITIONS["c4"][0], rom[i]["message"], json.dumps({"pts": pts, "scam": obj["scam"]})))
        rom_c5.append(record(CONDITIONS["c5"][0], rom[i]["message"], answer))
    # C6 (no filter): Romance's unfiltered teacher records
    rom_c6 = json.load(open(ROMANCE_C6_RECORDS))
    by_msg = {f"Message: {rom[i]['message']}": i for i in rom_order}
    rom_c6_ids = [by_msg.get(r["messages"][1]["content"]) for r in rom_c6]
    for cond, rom_records, rom_ids in (("c4", rom_c4, rom_c8_ids), ("c5", rom_c5, rom_c8_ids), ("c6", rom_c6, rom_c6_ids)):
        p_records, p_ids = psy(cond)
        save(out, f"loo_{cond}", p_records + rom_records, [f"psyscam:{i}" for i in p_ids] + [f"romance:{i}" for i in rom_ids])

    # C7 (no scam rules): a new teacher run on Romance train, filtered to correct answers
    for cond, run in (("c7", "norules"),):
        path = f"{teacher_dir}/{run}_romance.jsonl"
        if not os.path.exists(path):
            print(f"skip loo_{cond}: {path} missing")
            continue
        rows = [json.loads(line) for line in open(path)]
        keep = [r for r in sorted(rows, key=lambda r: r["id"]) if not r["error"] and r.get("thinking")
                and int(r["parsed"]["scam"]) == int(rom[r["id"]]["label"])]
        print(f"loo_{cond} Romance part: {len(rows)} teacher rows, accuracy {len(keep) / len(rows):.3f}")
        rom_part = [record(CONDITIONS[cond][0], rom[r["id"]]["message"], f"<think>{r['thinking']}</think>{r['raw_output']}")
                    for r in keep]
        p_records, p_ids = psy(cond)
        save(out, f"loo_{cond}", p_records + rom_part, [f"psyscam:{i}" for i in p_ids] + [f"romance:{r['id']}" for r in keep])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher-dir", default=TEACHER_DIR, help="outputs of teacher.py (generic, norules, norules_romance)")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    build_existing(args.out)
    build_from_teacher(args.out, args.teacher_dir)
    if WITH_ROMANCE:
        build_loo(args.out, args.teacher_dir)
    write_dataset_info(args.out)


if __name__ == "__main__":
    main()
