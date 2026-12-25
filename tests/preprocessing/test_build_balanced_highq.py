import json
import pytest
from scripts import build_balanced_highq as hq
from scripts import dataset_review_d2 as d2


def _record(identifier, system, user, assistant):
    msgs=[]
    if system: msgs.append({"role":"system","content":system})
    msgs.append({"role":"user","content":user})
    msgs.append({"role":"assistant","content":assistant})
    return {"id":identifier,"messages":msgs}


NEP="You are a helpful AI assistant that answers in Nepali."


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows), encoding="utf-8")


def test_highq_rejects_too_long_short_and_balances(tmp_path):
    src=tmp_path/"src"; src.mkdir()
    train=[
        _record("ok-nep", NEP, "नेपालको राजधानी के हो?", "नेपालको राजधानी काठमाडौं हो, यो नेपालको सबैभन्दा ठूलो सहर पनि हो।"),
        _record("ok-eng", "You are a helpful AI assistant.", "What is the capital of France?", "The capital of France is Paris, and it is also the largest city in the country."),
        _record("too-long", NEP, "नेपालको राजधानी के हो?", "नेपालको राजधानी काठमाडौं हो। " * 80),
        _record("too-short", NEP, "नमस्ते", "नमस्ते।"),
        _record("mismatch", NEP, "What is two plus two in mathematics today please?", "Two plus two equals four, and this is the correct mathematical answer to the question you asked me."),
    ]
    val=[_record("ok-val", NEP, "तपाईंको नाम के हो?", "मेरो नाम स्वचालित सहायक हो, म तपाईंलाई सहयोग गर्न सक्छु।")]
    _write(src/"train.jsonl", train)
    _write(src/"validation.jsonl", val)
    out=tmp_path/"out"
    report=hq.build(source_dir=src, output_dir=out)
    assert report["is_human_approval"] is False
    assert report["validation_copied_unchanged"] is True
    ids=[json.loads(l)["id"] for l in (out/"train.jsonl").read_text(encoding="utf-8").splitlines()]
    assert "ok-nep" in ids and "ok-eng" in ids
    assert "too-long" not in ids and "too-short" not in ids and "mismatch" not in ids
    assert report["exclusion_counts"]["train|assistant_too_long"]>=1
    # refuses overwrite
    with pytest.raises(hq.HighQError):
        hq.build(source_dir=src, output_dir=out)
