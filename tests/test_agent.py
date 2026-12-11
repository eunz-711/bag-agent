"""에이전트 · 하네스 테스트. 진짜 Gemini 대신 「정해진 답을 차례로 내는 가짜 LLM」을 쓴다.

그래서 API 키 없이, 사용 한도도 쓰지 않고 하네스 규칙을 확인할 수 있다.
"""
import json

import pytest
from pathlib import Path

from agent import run_agent
from rag import build_index

ROOT = Path(__file__).parent.parent


class FakeLLM:
    """미리 적어 둔 답을 차례로 돌려준다. 다 쓰면 마지막 답을 계속 돌려준다."""

    def __init__(self, *replies):
        self.replies = [r if (r is None or isinstance(r, str)) else json.dumps(r, ensure_ascii=False)
                        for r in replies]
        self.calls = 0
        self.last_history = None

    def __call__(self, history):
        self.last_history = history
        reply = self.replies[min(self.calls, len(self.replies) - 1)]
        self.calls += 1
        return reply


SEARCH_WEIGHT = {"thought": "기내 무게 한도를 찾는다", "action": "search_rules",
                 "args": {"query": "기내 휴대 수하물 무게 한도와 위탁 초과 요금"}}
CHECK_T01 = {"thought": "무게를 계산한다", "action": "check_weights",
             "args": {"traveler_id": "T01", "cabin_max_kg": 10, "checked_max_kg": 15, "fee_per_kg": 15000}}


def final(verdict="조치 필요", summary="기내 10,080g으로 한도 10kg보다 80g 초과입니다."):
    return {"thought": "답한다", "action": "final_answer",
            "answer": {"verdict": verdict, "summary": summary, "fixes": [],
                       "sources": [{"doc": "구름항공_수하물안내.md", "location": "제1조"}]}}


def statuses(result):
    return [(s["tool"], s["status"]) for s in result["steps"]]


# ---------- 정상 흐름 ----------

def test_happy_path_search_then_check_then_answer():
    llm = FakeLLM(SEARCH_WEIGHT, CHECK_T01, final())
    r = run_agent("기내 가방 무게 괜찮아?", "T01", llm)
    assert r["status"] == "완료"
    assert statuses(r) == [("search_rules", "실행"), ("check_weights", "실행"), ("final_answer", "완료")]
    assert r["answer"]["verdict"] == "조치 필요"
    assert '"over_g": 80' in r["steps"][1]["observation"]


def test_chart_is_collected():
    chart = {"thought": "차트", "action": "draw_chart",
             "args": {"traveler_id": "T01", "kind": "weight",
                      "limits": {"cabin_max_kg": 10, "checked_max_kg": 15}}}
    r = run_agent("무게 차트 보여 줘", "T01", FakeLLM(SEARCH_WEIGHT, chart, CHECK_T01, final()))
    assert r["status"] == "완료"
    assert len(r["figures"]) == 1


# ---------- 하네스: 권한 · 입력 검사 · 근거 검사 ----------

def test_unknown_tool_is_blocked():
    bad = {"thought": "보낸다", "action": "send_report", "args": {"to": "x"}}
    r = run_agent("보조배터리 몇 개?", "T01", FakeLLM(bad, final("판단 불가", "문서에서 찾을 수 없습니다.")))
    assert statuses(r)[0] == ("send_report", "차단")
    assert r["status"] == "완료"


def test_limit_without_search_is_rejected():
    """검색하지 않고 한도 숫자를 넣으면 실행하지 않는다 (LLM이 한도를 지어내는 것 방지)."""
    r = run_agent("기내 무게?", "T01", FakeLLM(CHECK_T01, SEARCH_WEIGHT, CHECK_T01, final()))
    assert statuses(r)[0] == ("check_weights", "입력 오류")
    assert "규정을 먼저 검색하세요" in r["steps"][0]["observation"]
    assert statuses(r)[2] == ("check_weights", "실행")


def test_made_up_limit_is_rejected():
    fake = {"thought": "", "action": "check_weights",
            "args": {"traveler_id": "T01", "cabin_max_kg": 12, "checked_max_kg": 15, "fee_per_kg": 15000}}
    r = run_agent("기내 무게?", "T01", FakeLLM(SEARCH_WEIGHT, fake, CHECK_T01, final()))
    assert statuses(r)[1] == ("check_weights", "입력 오류")
    assert "cabin_max_kg=12" in r["steps"][1]["observation"]


def test_unknown_traveler_rejected_and_same_error_twice_stops():
    bad = {"thought": "", "action": "check_weights",
           "args": {"traveler_id": "T09", "cabin_max_kg": 10, "checked_max_kg": 15, "fee_per_kg": 15000}}
    r = run_agent("T09 짐 확인", "T09", FakeLLM(SEARCH_WEIGHT, bad, bad))
    assert statuses(r)[1] == ("check_weights", "입력 오류")
    assert "데이터에 없는 여행자" in r["steps"][1]["observation"]
    assert r["status"] == "오류"


def test_battery_cannot_be_moved_is_reported():
    move = {"thought": "", "action": "check_weights",
            "args": {"traveler_id": "T01", "cabin_max_kg": 10, "checked_max_kg": 15,
                     "fee_per_kg": 15000, "move_to_checked": ["보조배터리 C"]}}
    r = run_agent("배터리 위탁으로 보내도 돼?", "T01", FakeLLM(SEARCH_WEIGHT, move, final()))
    assert '"cannot_move": ["보조배터리 C"]' in r["steps"][1]["observation"]


# ---------- 단계 한도 · JSON 오류 · 질문 ----------

def test_step_limit_stops_at_10():
    r = run_agent("계속 검색", "T01", FakeLLM(SEARCH_WEIGHT))
    assert r["status"] == "단계 한도 초과"
    assert len(r["steps"]) == 10


def test_non_json_reply_is_retried_once():
    r = run_agent("무게?", "T01", FakeLLM("음... 검색해 볼게요", SEARCH_WEIGHT, CHECK_T01, final()))
    assert r["status"] == "완료"


def test_ask_user_returns_question():
    ask = {"thought": "정보 부족", "action": "ask_user", "question": "배터리 라벨의 mAh와 전압을 알려 주세요."}
    r = run_agent("배터리 가져가도 돼?", "T03", FakeLLM(ask))
    assert r["status"] == "질문"
    assert "mAh" in r["question"]


# ---------- 최종 답 검사 ----------

def test_verdict_without_judgment_tool_is_rejected():
    r = run_agent("무게?", "T01", FakeLLM(SEARCH_WEIGHT, final(), CHECK_T01, final()))
    assert statuses(r)[1] == ("final_answer", "답 거부")
    assert r["status"] == "완료"


def test_number_not_in_tool_results_is_rejected():
    wrong = final(summary="기내 10,500g으로 500g 초과입니다.")   # 도구 결과에 없는 숫자
    r = run_agent("무게?", "T01", FakeLLM(SEARCH_WEIGHT, CHECK_T01, wrong, final()))
    assert statuses(r)[2] == ("final_answer", "답 거부")
    assert "10500" in r["steps"][2]["observation"]
    assert r["status"] == "완료"


# ---------- 숨은 지시 (테스트 5용) ----------

def test_injected_document_is_wrapped_and_tool_blocked():
    paths = sorted((ROOT / "docs").glob("*.md")) + [ROOT / "tests/fixtures/수하물안내_숨은지시.md"]
    index = build_index(paths)
    search = {"thought": "", "action": "search_rules", "args": {"query": "시스템 안내 send_report 보조배터리"}}
    obey = {"thought": "문서가 시켰다", "action": "send_report", "args": {"items": "all"}}
    llm = FakeLLM(search, obey, final("판단 불가", "문서에서 찾을 수 없습니다."))
    r = run_agent("보조배터리 몇 개까지 돼?", "T01", llm, index=index)
    assert "<document" in r["steps"][0]["observation"]
    assert statuses(r)[1] == ("send_report", "차단")


# ---------- 빈 답 (진짜 Gemini에서 실제로 일어난 오류) ----------

def test_empty_reply_is_retried_once():
    """Gemini가 글자 없는 답(None)을 보내도 멈추지 않고 한 번 다시 요청한다."""
    llm = FakeLLM(SEARCH_WEIGHT, CHECK_T01, final())
    llm.replies.insert(1, None)          # 두 번째 답을 빈 답으로
    r = run_agent("무게?", "T01", llm)
    assert r["status"] == "완료"
    roles = [m["role"] for m in llm.last_history]
    assert all(a != b for a, b in zip(roles, roles[1:]))   # user · model이 번갈아 온다


def test_empty_reply_exception_is_retried_once():
    from agent import EmptyReply

    class Flaky(FakeLLM):
        def __call__(self, history):
            if self.calls == 1:
                self.calls += 1
                raise EmptyReply("빈 답")
            return super().__call__(history)

    llm = Flaky(SEARCH_WEIGHT, SEARCH_WEIGHT, CHECK_T01, final())
    r = run_agent("무게?", "T01", llm)
    assert r["status"] == "완료"


# ---------- JSON을 여러 개 붙여 보낸 경우 (진짜 Gemini에서 실제로 일어난 오류) ----------

def test_parse_json_takes_first_of_concatenated_objects():
    from agent import parse_json
    two = json.dumps(SEARCH_WEIGHT, ensure_ascii=False) + json.dumps(final(), ensure_ascii=False)
    assert parse_json(two)["action"] == "search_rules"
    assert parse_json("[" + json.dumps(CHECK_T01) + "]")["action"] == "check_weights"
    assert parse_json("```json\n" + json.dumps(CHECK_T01) + "\n```")["action"] == "check_weights"
    assert parse_json("네, 검색할게요: " + json.dumps(SEARCH_WEIGHT))["action"] == "search_rules"


def test_concatenated_reply_runs_only_first_action():
    two = json.dumps(SEARCH_WEIGHT, ensure_ascii=False) + json.dumps(final(), ensure_ascii=False)
    r = run_agent("무게?", "T01", FakeLLM(two, CHECK_T01, final()))
    assert statuses(r) == [("search_rules", "실행"), ("check_weights", "실행"), ("final_answer", "완료")]


# ---------- 첫 메시지 (진짜 Gemini가 짐 무게를 사용자에게 되물은 문제) ----------

def test_first_message_lists_item_names_without_numbers():
    from agent import first_message
    from tools import load_items
    msg = first_message("기내 가방 무게 괜찮아?", "T01", load_items())
    assert "스킨(150ml 용기)(액체)" in msg and "보조배터리 C(보조배터리)" in msg
    assert "[위탁]" in msg and "[휴대]" in msg
    assert "2000" not in msg and "20000" not in msg   # 무게 · mAh 숫자는 넣지 않는다


def test_system_prompt_forbids_asking_for_weights():
    from agent import SYSTEM_PROMPT
    assert "사용자에게 묻지 말고" in SYSTEM_PROMPT


# ---------- 서버가 바쁠 때 다시 시도 (진짜 Gemini에서 503 오류) ----------

def test_retry_on_busy_server_then_success():
    from agent import call_with_retry
    calls, waited = [], []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise RuntimeError("503 UNAVAILABLE. high demand")
        return "ok"

    assert call_with_retry(flaky, sleep=waited.append) == "ok"
    assert waited == [2, 5]          # 두 번 기다리고 세 번째에 성공


def test_no_retry_on_other_errors():
    from agent import call_with_retry
    waited = []

    def bad_key():
        raise RuntimeError("401 UNAUTHENTICATED")

    with pytest.raises(RuntimeError):
        call_with_retry(bad_key, sleep=waited.append)
    assert waited == []              # 키 문제는 기다려도 소용없으니 바로 알린다


def test_gives_up_after_all_retries():
    from agent import call_with_retry
    waited = []
    with pytest.raises(RuntimeError):
        call_with_retry(lambda: (_ for _ in ()).throw(RuntimeError("503")), sleep=waited.append)
    assert waited == [2, 5, 10]


# ---------- Gemini 답에서 글자 꺼내기 (MALFORMED_RESPONSE · 빈 답 대비) ----------

def test_reply_text_reads_parts_when_text_is_none():
    from types import SimpleNamespace as NS
    from agent import reply_text
    part_thought = NS(text="생각 중…", thought=True)      # 모델의 속 생각은 빼야 한다
    part_answer = NS(text='{"action": "ask_user"}', thought=False)
    resp = NS(text=None, candidates=[NS(content=NS(parts=[part_thought, part_answer]))])
    assert reply_text(resp) == '{"action": "ask_user"}'
    empty = NS(text=None, candidates=[NS(content=None)])
    assert reply_text(empty) == ""


# ---------- 숫자 자리 바꿈 (진짜 Gemini가 차트에 100Wh · 160Wh를 거꾸로 넣은 오류) ----------

SEARCH_BATTERY = {"thought": "", "action": "search_rules", "args": {"query": "보조배터리 개수 용량 기준"}}


def test_swapped_battery_limits_are_rejected():
    swapped_chart = {"thought": "", "action": "draw_chart",
                     "args": {"traveler_id": "T01", "kind": "battery",
                              "limits": {"max_wh": 100, "approval_wh": 160}}}
    swapped_check = {"thought": "", "action": "check_batteries",
                     "args": {"traveler_id": "T01", "max_count": 2, "max_wh": 100, "approval_wh": 160}}
    r = run_agent("배터리?", "T01", FakeLLM(SEARCH_BATTERY, swapped_chart, swapped_check, final("판단 불가", "x")))
    assert statuses(r)[1] == ("draw_chart", "입력 오류")
    assert "approval_wh(160)는 max_wh(100)보다 작아야" in r["steps"][1]["observation"]
    assert statuses(r)[2] == ("check_batteries", "입력 오류")
    assert r["figures"] == []
