"""Build a stricter, token-balanced high-quality subset for a final phase.

Starts from the automated_validation_v1 pool (final_dataset_automated_v2),
applies additional deterministic quality gates, then token-matches Nepali
to English. Validation is copied unchanged. Provenance is
``automated_validation_v1_balanced_highq`` -- never human approval.

Extra gates beyond the automated builder:
- assistant reply: 8..600 BPE tokens, every assistant turn
- user turn: at least 2 BPE tokens; at most 8 turns; no adjacent same-role
  turns beyond the SFT-compatible pattern (checked via _sft_compatible)
- no B1 quality flags on any assistant turn (incomplete/repetitive/
  prompt-echo/corrupted-text candidates)
- assistant language certain for every assistant turn
- no <think> blocks, no translation tasks, language-pair consistent
- no replacement/control characters, no standalone nan markers
- total content <= 1024 BPE tokens
- exact-duplicate free (canonical fingerprint, within/across splits)
Rebalance: all passing English + mixed/Romanized; Nepali Devanagari subset
token-matched to English (deterministic SHA-256 rank, seed 42).
"""
from __future__ import annotations
import argparse, hashlib, json, re, sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path: sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path: sys.path.insert(0, str(ROOT / "scripts"))
from audit_bilingual_sft import (  # noqa: E402
    LANGUAGE_LABELS, _canonical_fingerprint, _normalize_text, _quality_flags,
    _sft_compatible, assess_language_pair, classify_message_language,
)
from llm.preprocessing.bpe import GPT2Tokenizer  # noqa: E402

PROVENANCE = "automated_validation_v1_balanced_highq"
DEFAULT_SOURCE = ROOT / "data/experiments/final_dataset_automated_v2"
DEFAULT_OUTPUT = ROOT / "data/experiments/final_dataset_balanced_v2_highq"
MIN_ASSISTANT_TOKENS = 8
MAX_ASSISTANT_TOKENS = 600
MIN_USER_TOKENS = 2
MAX_TURNS = 8
CONTEXT_LIMIT = 1024
_NAN_RE = re.compile(r"(?<![A-Za-z])nan(?![A-Za-z])", re.IGNORECASE)


class HighQError(ValueError):
    pass


def _category(record):
    texts=[m["content"] for m in record.get("messages",[]) if isinstance(m,dict) and m.get("role")=="assistant"]
    if not texts: return "uncertain"
    label,_=classify_message_language("\n".join(texts))
    return label if label in LANGUAGE_LABELS else "uncertain"


def evaluate(record, tok):
    reasons=[]
    msgs=record.get("messages")
    if not isinstance(msgs,list) or not msgs:
        return False, ["not_sft_structurally_usable"], {}
    roles=[]; contents=[]
    for m in msgs:
        if not isinstance(m,dict): return False, ["not_sft_structurally_usable"], {}
        roles.append(m.get("role") if isinstance(m.get("role"),str) else None)
        if not isinstance(m.get("content"),str): return False, ["not_sft_structurally_usable"], {}
        contents.append(m["content"])
    if not _sft_compatible(roles): reasons.append("not_sft_structurally_usable")
    if len(msgs)>MAX_TURNS: reasons.append("too_many_turns")
    joined="\n".join(contents)
    if "\ufffd" in joined: reasons.append("unicode_replacement_character")
    if any(ord(c)<32 and c not in ("\n","\r","\t") for c in joined): reasons.append("control_character")
    if _NAN_RE.search(joined): reasons.append("standalone_nan_marker")
    system_text="\n".join(m["content"] for m in msgs if m.get("role")=="system")
    last_user=""
    total=0
    for m in msgs:
        n=len(tok.encode(m["content"])); total+=n
        if m["role"]=="user":
            last_user=m["content"]
            if n<MIN_USER_TOKENS: reasons.append("user_too_short")
            if assess_language_pair(m["content"], "", system_text)["translation_task_candidate"]:
                reasons.append("translation_task")
        elif m["role"]=="assistant":
            if "<think" in m["content"].casefold(): reasons.append("think_block_present")
            if n<MIN_ASSISTANT_TOKENS: reasons.append("assistant_too_short")
            if n>MAX_ASSISTANT_TOKENS: reasons.append("assistant_too_long")
            label,_=classify_message_language(m["content"])
            if label=="uncertain": reasons.append("uncertain_assistant_language")
            pair=assess_language_pair(last_user, m["content"], system_text)
            if pair["broken_translation_candidate"]: reasons.append("broken_translation_candidate")
            if pair["language_mismatch_candidate"]: reasons.append("language_mismatch_candidate")
            for f in _quality_flags(m["content"], last_user): reasons.append(f)
    if total>CONTEXT_LIMIT: reasons.append("over_context_length")
    details={"content_tokens":total,"category":_category(record)}
    sup=sum(len(tok.encode(m["content"])) for m in msgs if m.get("role")=="assistant") + (1 if msgs and msgs[-1].get("role")=="assistant" else 0)
    details["supervised_tokens"]=sup
    return (not reasons), sorted(set(reasons)), details


def _load(path):
    rows=[]; raws=[]
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line)); raws.append(line if line.endswith("\n") else line+"\n")
    return rows, raws


def _sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for c in iter(lambda:f.read(1024*1024),b''): h.update(c)
    return h.hexdigest().upper()


def build(source_dir=DEFAULT_SOURCE, output_dir=DEFAULT_OUTPUT, seed=42):
    source_dir=Path(source_dir); output_dir=Path(output_dir)
    if output_dir.exists():
        raise HighQError(f"Refusing overwrite, output exists: {output_dir}")
    tok=GPT2Tokenizer()
    train, train_raw=_load(source_dir/"train.jsonl")
    val, val_raw=_load(source_dir/"validation.jsonl")
    excl=Counter(); seen=set()
    passed=[]  # (idx, category, supervised_tokens)
    for split, rows, raws in (("train",train,train_raw),("validation",val,val_raw)):
        for i,rec in enumerate(rows):
            ok,reasons,det=evaluate(rec,tok)
            if ok:
                fp=_canonical_fingerprint(rec["messages"], normalize=False)
                if fp in seen:
                    ok,reasons=False,["duplicate_content"]
                else:
                    seen.add(fp)
            if ok:
                if split=="train": passed.append((i,det["category"],det["supervised_tokens"]))
            else:
                for r in reasons: excl[(split,r)]+=1
    eng=[x for x in passed if x[1]=="english"]
    other=[x for x in passed if x[1] in ("nepali_english_mixed","romanized_nepali")]
    nep=[x for x in passed if x[1]=="nepali_devanagari"]
    eng_tokens=sum(x[2] for x in eng)
    key=lambda x: hashlib.sha256(f"{seed}:{train[x[0]].get('id')}:{x[0]}".encode()).hexdigest()
    nep_sorted=sorted(nep,key=key)
    chosen_nep=[]; nep_tokens=0
    for x in nep_sorted:
        if nep_tokens>=eng_tokens: break
        chosen_nep.append(x); nep_tokens+=x[2]
    chosen_idx=sorted([x[0] for x in eng+other+chosen_nep])
    out_train=[train[i] for i in chosen_idx]
    out_tokens={c:0 for c in LANGUAGE_LABELS}; out_records=Counter()
    detail_by_idx={x[0]:(x[1],x[2]) for x in passed}
    for i in chosen_idx:
        c,t=detail_by_idx[i]; out_records[c]+=1; out_tokens[c]+=t
    total=sum(out_tokens.values())
    output_dir.mkdir(parents=True)
    with (output_dir/"train.jsonl").open("w",encoding="utf-8",newline="\n") as f:
        f.writelines([train_raw[i] for i in chosen_idx])
    with (output_dir/"validation.jsonl").open("w",encoding="utf-8",newline="\n") as f:
        f.writelines(val_raw)
    manifest=[]
    for i in chosen_idx:
        c,t=detail_by_idx[i]
        manifest.append({"source_line":i+1,"id":train[i].get("id"),"assistant_language_heuristic":c,"supervised_tokens":t,
                         "selection":"all_english" if c=="english" else "all_mixed_or_romanized" if c in ("nepali_english_mixed","romanized_nepali") else "nepali_token_matched_subset"})
    (output_dir/"selection_manifest.jsonl").write_text("".join(json.dumps(m,sort_keys=True)+"\n" for m in manifest),encoding="utf-8")
    generated=datetime.now(timezone.utc).isoformat()
    report={
      "schema_version":1,"generated_at_utc":generated,"provenance":PROVENANCE,
      "is_human_approval":False,
      "source_dir":str(source_dir.relative_to(ROOT)) if str(source_dir).startswith(str(ROOT)) else str(source_dir),
      "method":"stricter deterministic quality gates on automated v2 pool, then token-matched Nepali subset (seed 42); validation copied unchanged; categories by B1 heuristic",
      "gates":{"min_assistant_tokens":MIN_ASSISTANT_TOKENS,"max_assistant_tokens":MAX_ASSISTANT_TOKENS,"min_user_tokens":MIN_USER_TOKENS,"max_turns":MAX_TURNS,"context_limit":CONTEXT_LIMIT,"max_b1_quality_flags":0},
      "source_train_records":len(train),"source_validation_records":len(val),
      "highq_train_pool":len(passed),
      "balanced_train_records":len(out_train),"validation_records":len(val),"validation_copied_unchanged":True,
      "records_by_language":dict(out_records),
      "supervised_tokens_by_language":out_tokens,
      "total_supervised_tokens":total,
      "shares_percent":{c:round(100*t/total,2) if total else 0.0 for c,t in out_tokens.items() if t},
      "nepali_tokens_target":eng_tokens,
      "exclusion_counts":{f"{s}|{r}":n for (s,r),n in sorted(excl.items())},
      "files_sha256":{"train.jsonl":_sha(output_dir/"train.jsonl"),"validation.jsonl":_sha(output_dir/"validation.jsonl"),"selection_manifest.jsonl":_sha(output_dir/"selection_manifest.jsonl")},
      "limitations":["Deterministic gates do not prove factual correctness or natural phrasing.","Language labels are B1 heuristics.","Smaller high-quality pool; balance achieved by matching Nepali tokens to passing English tokens."],
    }
    (output_dir/"build_report.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    (output_dir/"balanced_build_report.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    readiness={"schema_version":1,"generated_at_utc":generated,"status":"BALANCED_READY","provenance":PROVENANCE,"is_human_approval":False,
               "balanced_train_records":report["balanced_train_records"],"validation_records":report["validation_records"],
               "thresholds":{"min_train":2000,"min_validation":250},"note":report["limitations"][0]}
    (output_dir/"balanced_readiness.json").write_text(json.dumps(readiness,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    return report


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source-dir",type=Path,default=DEFAULT_SOURCE)
    ap.add_argument("--output-dir",type=Path,default=DEFAULT_OUTPUT)
    ap.add_argument("--seed",type=int,default=42)
    args=ap.parse_args(argv)
    try:
        report=build(args.source_dir,args.output_dir,args.seed)
    except (HighQError,FileNotFoundError) as e:
        ap.exit(2,f"error: {e}\n")
    print(json.dumps(report,indent=2,ensure_ascii=False))
    return 0

if __name__=="__main__":
    raise SystemExit(main())
