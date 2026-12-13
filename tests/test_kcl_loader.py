import json

import pytest

from rag_lift.data import kcl

LONG = "상고이유를 판단한다.\\n" + "가" * 400


def _row(label="C", precs=None, meta="변호사 시험 13회차 민사법 선택형 문  1."):
    if precs is None:
        precs = [json.dumps({"[2014다211978]": LONG}, ensure_ascii=False)]
    return {
        "meta": meta,
        "question": "옳은 것은?",
        "A": "가", "B": "나", "C": "다", "D": "라", "E": "마",
        "label": label,
        "supporting_precedents": precs,
    }


def test_clean_text_restores_newlines():
    assert kcl.clean_text("  가\\n나\\t다 ") == "가\n나\t다"


def test_parse_meta():
    m = kcl.parse_meta("변호사 시험 14회차 공법 선택형 문 38.")
    assert (m["exam_round"], m["subject"], m["number"]) == (14, "공법", 38)


def test_convert_schema_and_dedup():
    short = json.dumps({"[2003다16238]": "원심판결을 파기하고, 사건을 서울고등법원에 환송한다."}, ensure_ascii=False)
    long_ = json.dumps({"[2014다211978]": LONG}, ensure_ascii=False)
    items, passages = kcl.convert([_row(precs=[short, long_]), _row(label="A", precs=[long_])])

    assert len(items) == 2 and len(passages) == 2
    it = items[0]
    assert it["qid"] == "kcl_mcqa_0001"
    assert it["answer_type"] == "mcqa" and it["gold_answer"] == "C"
    assert it["question"].splitlines()[-1] == "E. 마"
    assert it["gold_evidence_ids"] == ["prec_0001", "prec_0002"]
    assert it["meta"]["gold_usable_ids"] == ["prec_0002"]
    assert items[1]["gold_evidence_ids"] == ["prec_0002"]  # 같은 사건번호는 같은 doc_id

    p = {p["doc_id"]: p for p in passages}
    assert p["prec_0001"]["usable"] is False
    assert p["prec_0002"]["usable"] is True
    assert "\n" in p["prec_0002"]["text"] and "\\n" not in p["prec_0002"]["text"]
    assert p["prec_0002"]["case_no"] == "2014다211978"


def test_item_without_usable_gold_is_excluded():
    short = json.dumps({"[2014다68440]": ""}, ensure_ascii=False)
    items, _ = kcl.convert([_row(precs=[short]), _row()])
    assert items[0]["meta"]["excluded"] is True
    assert items[0]["meta"]["exclude_reason"] == "no_usable_gold_evidence"
    assert items[1]["meta"]["excluded"] is False
    assert [it["qid"] for it in kcl.active_items(items)] == ["kcl_mcqa_0002"]


def test_convert_rejects_bad_label():
    with pytest.raises(ValueError):
        kcl.convert([_row(label="F")])


def test_convert_rejects_conflicting_text():
    a = json.dumps({"[1]": LONG}, ensure_ascii=False)
    b = json.dumps({"[1]": LONG + "다름"}, ensure_ascii=False)
    with pytest.raises(ValueError):
        kcl.convert([_row(precs=[a]), _row(precs=[b])])
