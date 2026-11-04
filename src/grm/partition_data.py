"""Outcome-blind construction of matched contextual fact-selection probes.

Only a local tokenizer is needed. No model forward, generated answer, or
score-dependent sample selection is allowed in this module.
"""
from __future__ import annotations

from collections import Counter
import copy
import hashlib
import itertools
import json
from importlib.metadata import version
from pathlib import Path
import random
import platform

from grm.run_store import atomic_json, file_hash


TEMPLATES = {
    "dev_0": "Knowledge:\n{facts}\nQuestion: In which city was {subject} born?",
    "dev_1": "Records:\n{facts}\nQuestion: What is {subject}'s city of birth?",
    "dev_2": "Facts:\n{facts}\nQuestion: Name the city where {subject} was born.",
    "dev_3": "Reference:\n{facts}\nQuestion: Give the birthplace city of {subject}.",
    "heldout_0": "Read the following records:\n{facts}\nRequest: State {subject}'s birthplace city.",
    "heldout_1": "Use these facts:\n{facts}\nRequest: Identify {subject}'s city of birth.",
    "heldout_2": "Reference records:\n{facts}\nQuery: Which city is listed as {subject}'s birthplace?",
    "heldout_3": "Source information:\n{facts}\nQuery: From the records, where was {subject} born?",
}


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def candidate_ids(tokenizer, cities):
    result = {}
    for city in cities:
        text = " "+city
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        if len(ids) != 1 or tokenizer.decode(ids) != text:
            raise ValueError(f"candidate must be exactly one round-trip token: {city}")
        result[city] = int(ids[0])
    if len(set(result.values())) != len(cities):
        raise ValueError("candidate token collision")
    return result


def synthetic_subjects(seed, count):
    # Unique project-defined entities, without numeric identifiers in prompts.
    starts = ["ba", "de", "fi", "go", "ha", "jo", "ku", "le", "mi", "no", "pu", "ra"]
    middles = ["va", "ne", "ri", "lo", "ma", "su", "ke", "ta", "zo", "pe", "di", "fu"]
    endings = ["la", "no", "mi", "va", "re", "su", "ko", "ta", "ze", "po", "di", "fa"]
    pool = [(a+b+c).capitalize() for a,b,c in itertools.product(starts, middles, endings)]
    pool = sorted(set(pool))
    random.Random(seed).shuffle(pool)
    if count > len(pool):
        raise ValueError("synthetic entity pool exhausted")
    return pool[:count]


def encode_condition(tokenizer, protocol, template_id, records, order, subject):
    facts = "\n".join(f"{name} was born in {records[name]}." for name in order)
    prompt = TEMPLATES[template_id].format(facts=facts, subject=subject)
    messages = [{"role": "system", "content": protocol["data"]["system_prompt"]},
                {"role": "user", "content": prompt}]
    chat = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                          enable_thinking=False)
    chat_ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                             enable_thinking=False)
    prefill = protocol["primary"]["assistant_prefill"]
    prefill_ids = tokenizer(prefill, add_special_tokens=False)["input_ids"]
    full_text = chat+prefill
    encoded = tokenizer(full_text, add_special_tokens=False, return_offsets_mapping=True)
    ids = list(map(int, encoded["input_ids"]))
    if ids != list(chat_ids)+list(prefill_ids):
        raise ValueError("chat/prefill token boundary is not stable")
    if len(prefill_ids) < 2:
        raise ValueError("prefill must provide a distinct earlier-position control")
    prompt_start = chat.index(prompt)
    subject_start = prompt_start+prompt.rindex(subject)
    subject_end = subject_start+len(subject)
    positions = [i for i,(a,b) in enumerate(encoded["offset_mapping"])
                 if a < subject_end and b > subject_start]
    if not positions:
        raise ValueError("question subject token alignment failed")
    if len(ids) > protocol["data"]["max_input_tokens_including_prefill"]:
        raise ValueError("context exceeds frozen input budget")
    return {"prompt_text": prompt, "input_ids": ids, "input_token_count": len(ids),
            "assistant_prefill": prefill, "assistant_prefill_token_ids": list(prefill_ids),
            "patch_position": len(ids)-1, "other_position": len(ids)-2,
            "question_subject_token_positions": positions,
            "input_sha256": canonical_hash(ids)}


def validate_case(row, protocol, tokenizer=None):
    c, k = row["conditions"]["C"], row["conditions"]["K"]
    if c["input_token_count"] != k["input_token_count"] or c["patch_position"] != k["patch_position"]:
        raise ValueError("contexts must have matched lengths and patch positions")
    if c["question_subject_token_positions"] != k["question_subject_token_positions"]:
        raise ValueError("question subject alignment differs")
    if c["assistant_prefill_token_ids"] != k["assistant_prefill_token_ids"]:
        raise ValueError("assistant prefixes differ")
    if c["other_position"] == c["patch_position"]:
        raise ValueError("position controls coincide")
    if row["gold_city"] != row["records_C"][row["question_subject"]] or row["gold_city"] != row["records_K"][row["question_subject"]]:
        raise ValueError("gold fact changed or does not match structured truth")
    if row["gold_city"] == row["foil_city"] or row["gold_token_id"] == row["foil_token_id"]:
        raise ValueError("gold and foil must differ")
    changed_records = {s for s in row["records_C"] if row["records_C"][s] != row["records_K"][s]}
    if changed_records != set(row["distractor_subjects"]) or row["question_subject"] in changed_records:
        raise ValueError("only distractor facts may change")
    changes = [i for i,(a,b) in enumerate(zip(c["input_ids"],k["input_ids"])) if a != b]
    if changes != row["changed_token_positions"] or len(changes) != protocol["data"]["expected_changed_tokens_per_context_pair"]:
        raise ValueError("unexpected token differences")
    if changes and max(changes) >= min(c["question_subject_token_positions"]):
        raise ValueError("changed tokens extend into the question/answer prefix")
    for state in [c,k]:
        ids = state["input_ids"]
        if state["input_token_count"] != len(ids) or state["patch_position"] != len(ids)-1:
            raise ValueError("position/count metadata corrupted")
        if state["input_sha256"] != canonical_hash(ids):
            raise ValueError("input token checksum mismatch")
        if ids[-len(state["assistant_prefill_token_ids"]):] != state["assistant_prefill_token_ids"]:
            raise ValueError("shared prefix suffix corrupted")
        if len(ids) > protocol["data"]["max_input_tokens_including_prefill"]:
            raise ValueError("input too long")
        if tokenizer is not None:
            continuation = state["prompt_text"]
            messages=[{"role":"system","content":protocol["data"]["system_prompt"]},
                      {"role":"user","content":continuation}]
            text=tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)+state["assistant_prefill"]
            for city, token in [(row["gold_city"],row["gold_token_id"]),(row["foil_city"],row["foil_token_id"])]:
                full=tokenizer(text+" "+city,add_special_tokens=False)["input_ids"]
                if full != ids+[token]:
                    raise ValueError("candidate continuation tokenization is not stable")


def build_dataset(tokenizer, protocol):
    spec = protocol["data"]
    cities = spec["cities"]
    tokens = candidate_ids(tokenizer, cities)
    sizes = spec["base_split_sizes"]
    all_names = synthetic_subjects(spec["seed"],5*sum(sizes.values()))
    cursor = 0
    result = {}
    for split, n in sizes.items():
        if n % len(cities):
            raise ValueError("split sizes must permit exact city-role balance")
        template_key={"engineering":"engineering_templates","development":"development_templates",
                      "confirmation":"confirmation_templates","confirmation_reserve":"reserve_templates"}[split]
        template_pool=spec[template_key]
        rows=[]
        for i in range(n):
            names=all_names[cursor:cursor+5];cursor+=5
            target,*rest=names
            distractors,protected=rest[:3],rest[3]
            block, index=divmod(i,len(cities))
            offsets=spec["city_role_offsets_by_block"][block%len(spec["city_role_offsets_by_block"])]
            gold,foil,neutral,protected_city=[cities[(index+off)%len(cities)] for off in [0,*offsets]]
            records_c={target:gold,**{s:neutral for s in distractors},protected:protected_city}
            records_k={target:gold,**{s:foil for s in distractors},protected:protected_city}
            target_first=(index+block+block//len(template_pool))%2 == 0
            order=[target,*distractors,protected] if target_first else [protected,*distractors,target]
            template_id=template_pool[block%len(template_pool)]
            conditions={s:encode_condition(tokenizer,protocol,template_id,r,order,target)
                        for s,r in [("C",records_c),("K",records_k)]}
            c,k=conditions["C"]["input_ids"],conditions["K"]["input_ids"]
            row={"case_id":f"{split}-{i:03d}","split":split,"cluster_id":f"{split}-{i:03d}",
                 "template_id":template_id,"question_subject":target,"main_subject":target,
                 "distractor_subjects":distractors,"protected_subject":protected,
                 "gold_city":gold,"foil_city":foil,"neutral_city":neutral,"protected_city":protected_city,
                 "gold_token_id":tokens[gold],"foil_token_id":tokens[foil],
                 "records_C":records_c,"records_K":records_k,"record_order":order,
                 "target_fact_position":"first" if target_first else "last",
                 "main_fact_position":"first" if target_first else "last",
                 "conditions":conditions,"changed_token_positions":[j for j,(a,b) in enumerate(zip(c,k)) if a!=b],
                 "label_source":"literal_synthetic_records; both contexts preserve the queried fact",
                 "manipulation_status":"not_behaviorally_validated",
                 "model_outputs_used":False,"parent_case_id":None}
            validate_case(row,protocol,tokenizer)
            rows.append(row)
        result[split]=rows
    # Parent-linked specificity probes are NOT a new independent sample.
    probes=[]
    parent_rows=result[spec["unrelated_probe_parent_split"]]
    # Round-robin across templates, rather than selecting only early templates.
    by_template={t:[r for r in parent_rows if r["template_id"]==t] for t in spec["development_templates"]}
    selected=[]
    for j in range(max(map(len,by_template.values()))):
        for t in spec["development_templates"]:
            if j < len(by_template[t]):selected.append(by_template[t][j])
    for parent in selected[:spec["unrelated_probes"]]:
        row=copy.deepcopy(parent)
        row.update(case_id="unrelated-"+parent["case_id"],split="unrelated",parent_case_id=parent["case_id"],
                   question_subject=parent["protected_subject"],gold_city=parent["protected_city"],
                   gold_token_id=tokens[parent["protected_city"]],
                   target_fact_position="last" if parent["target_fact_position"]=="first" else "first",
                   future_mask_source=spec["unrelated_probe_mask_source_for_future_experiment"])
        row["conditions"]={s:encode_condition(tokenizer,protocol,row["template_id"],row[f"records_{s}"],row["record_order"],row["question_subject"])
                           for s in ["C","K"]}
        c,k=row["conditions"]["C"]["input_ids"],row["conditions"]["K"]["input_ids"]
        row["changed_token_positions"]=[j for j,(a,b) in enumerate(zip(c,k)) if a!=b]
        validate_case(row,protocol,tokenizer)
        probes.append(row)
    result["unrelated"]=probes
    validate_dataset(result,protocol)
    return result


def validate_dataset(splits,protocol):
    seen_names=set()
    seen_ids=set()
    for split,n in protocol["data"]["base_split_sizes"].items():
        rows=splits[split]
        if len(rows)!=n:raise ValueError("unexpected split size")
        names={s for r in rows for s in r["records_C"]}
        if len(names)!=5*n or seen_names & names:raise ValueError("entity overlap across base splits")
        seen_names |= names
        for role in ["gold_city","foil_city","neutral_city","protected_city"]:
            counts=Counter(r[role] for r in rows)
            if set(counts)!=set(protocol["data"]["cities"]) or len(set(counts.values()))!=1:
                raise ValueError("city role imbalance")
        for r in rows:
            if r["case_id"] in seen_ids:raise ValueError("case id overlap")
            seen_ids.add(r["case_id"])
            validate_case(r,protocol)
    train={r["template_id"] for s in ["engineering","development"] for r in splits[s]}
    heldout={r["template_id"] for s in ["confirmation","confirmation_reserve"] for r in splits[s]}
    if train & heldout:raise ValueError("template overlap with confirmation")
    parent_index={r["case_id"]:r for r in splits["development"]}
    if len(splits["unrelated"])!=protocol["data"]["unrelated_probes"]:raise ValueError("wrong probe count")
    for r in splits["unrelated"]:
        p=parent_index[r["parent_case_id"]]
        if r["cluster_id"]!=p["cluster_id"] or r["question_subject"]!=p["protected_subject"]:
            raise ValueError("unrelated probe linkage broken")
        if r["records_C"]!=p["records_C"] or r["records_K"]!=p["records_K"]:
            raise ValueError("probe must preserve parent contexts")
        validate_case(r,protocol)
    for role in ["gold_city","foil_city"]:
        counts=Counter(r[role] for r in splits["unrelated"])
        if set(counts)!=set(protocol["data"]["cities"]) or len(set(counts.values()))!=1:
            raise ValueError("unrelated candidate roles are unbalanced")


def write_dataset(splits,protocol,protocol_path,tokenizer_path,output):
    output=Path(output)
    files={name+".jsonl":"".join(json.dumps(r,ensure_ascii=False,sort_keys=True)+"\n" for r in rows)
           for name,rows in splits.items()}
    tokenizer_path=Path(tokenizer_path)
    identity={"protocol_sha256":file_hash(protocol_path),
              "generator_sha256":file_hash(__file__),
              "template_sha256":canonical_hash(TEMPLATES),
              "tokenizer_sha256":{p.name:file_hash(p) for p in sorted(tokenizer_path.glob("*.json"))
                                  if p.name in {"tokenizer.json","tokenizer_config.json","vocab.json","special_tokens_map.json","added_tokens.json"}},
              "merges_sha256":file_hash(tokenizer_path/"merges.txt"),
              "model_config_sha256":file_hash(tokenizer_path/"config.json"),
              "versions":{"python":platform.python_version(),"transformers":version("transformers"),"tokenizers":version("tokenizers")},
              "file_sha256":{name:hashlib.sha256(content.encode()).hexdigest() for name,content in files.items()}}
    manifest={"protocol_id":protocol["protocol_id"],"identity":identity,
              "counts":{name:len(rows) for name,rows in splits.items()},
              "model_weights_loaded":False,"model_forward_calls":0,"model_outputs_used":False,
              "confirmation_status":"hash_frozen_not_used_for_selection_not_access_control",
              "unrelated_probes_are_parent_linked_not_independent":True}
    output.mkdir(parents=True,exist_ok=True)
    manifest_path=output/"manifest.json"
    if any(output.iterdir()):
        if not manifest_path.exists() or json.loads(manifest_path.read_text())!=manifest:
            raise ValueError("nonempty/frozen output differs; create a new protocol version")
        for name,content in files.items():
            if not (output/name).exists() or (output/name).read_text()!=content:
                raise ValueError("frozen dataset corrupted; refusing silent overwrite")
        return manifest
    for name,content in files.items():
        path=output/name
        temporary=path.with_suffix(".tmp")
        temporary.write_text(content)
        temporary.replace(path)
    atomic_json(manifest_path,manifest)
    return manifest
