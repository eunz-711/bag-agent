"""하네스: LLM이 고른 행동을 실행하기 전에 검사하고 기록한다 (SPEC.md 6장).

- check_permission: 권한 표에 있는 도구만 실행
- validate_args:    도구 입력값 검사
- check_grounded:   규정 숫자가 이번 실행에서 검색한 문서에 있는지 확인
- validate_final:   최종 답 검사
단계 한도와 실행 기록은 agent.py의 run_agent가 이 파일의 값을 써서 처리한다.
"""
import re

MAX_STEPS = 10           # 단계 한도
MAX_OBSERVATION = 1500   # LLM에 돌려주는 관찰 글자 수 한도
MAX_QUERY = 200

# 권한 표: 표에 없는 도구는 모두 금지(차단). 이 앱은 읽기 전용이라 모두 「자동」이다.
PERMISSIONS = {
    "search_rules": "자동",
    "check_weights": "자동",
    "check_batteries": "자동",
    "check_cabin_items": "자동",
    "draw_chart": "자동",
}

# 도구별로 받을 수 있는 입력값 (필수, 선택)
ARGS = {
    "search_rules": ({"query"}, set()),
    "check_weights": ({"traveler_id", "cabin_max_kg", "checked_max_kg", "fee_per_kg"},
                      {"checked_hard_max_kg", "move_to_checked", "remove"}),
    "check_batteries": ({"traveler_id", "max_count", "max_wh", "approval_wh"}, set()),
    "check_cabin_items": ({"traveler_id", "max_ml", "max_total_ml", "lighter_max"}, set()),
    "draw_chart": ({"traveler_id", "kind", "limits"}, set()),
}

# 근거 검사: 입력값 이름 → 검색한 문서에 있어야 하는 글자 모양
_UNITS = {
    "cabin_max_kg": lambda v: [f"{v}kg"],
    "checked_max_kg": lambda v: [f"{v}kg"],
    "checked_hard_max_kg": lambda v: [f"{v}kg"],
    "fee_per_kg": lambda v: [f"{v:,}원", f"{v}원"],
    "max_count": lambda v: [f"{v}개"],
    "max_wh": lambda v: [f"{v}Wh"],
    "approval_wh": lambda v: [f"{v}Wh"],
    "max_ml": lambda v: [f"{v}ml"],
    "max_total_ml": lambda v: [f"{v}ml"] + (["1L", "1리터"] if v == 1000 else []),
    "lighter_max": lambda v: [f"{v}개"],
}

VERDICTS = {"가능", "조치 필요", "불가", "판단 불가"}
JUDGE_TOOLS = {"check_weights", "check_batteries", "check_cabin_items"}


def check_permission(tool):
    """권한 표에 있으면 「자동」, 없으면 「차단」을 돌려준다."""
    return PERMISSIONS.get(tool, "차단")


def _is_nonneg_int(v):
    return isinstance(v, int) and not isinstance(v, bool) and v >= 0


def validate_args(tool, args, traveler_ids, item_names):
    """입력값을 검사한다. 문제가 없으면 None, 있으면 오류 문장을 돌려준다.

    traveler_ids: 데이터에 있는 여행자 번호 집합
    item_names:   {여행자 번호: 그 여행자의 물건 이름 집합}
    """
    if not isinstance(args, dict):
        return "args는 JSON 객체여야 합니다."
    required, optional = ARGS[tool]
    missing = required - args.keys()
    if missing:
        return f"빠진 입력값: {sorted(missing)}"
    unknown = args.keys() - required - optional
    if unknown:
        return f"알 수 없는 입력값: {sorted(unknown)}"

    if tool == "search_rules":
        q = args["query"]
        if not isinstance(q, str) or not q.strip() or len(q) > MAX_QUERY:
            return f"query는 1~{MAX_QUERY}자 문장이어야 합니다."
        return None

    tid = args["traveler_id"]
    if tid not in traveler_ids:
        return f"데이터에 없는 여행자입니다: {tid}"

    numbers = {k: v for k, v in args.items() if k in _UNITS}
    if tool == "draw_chart":
        if args["kind"] not in ("weight", "battery"):
            return "kind는 'weight' 또는 'battery'여야 합니다."
        need = {"weight": {"cabin_max_kg", "checked_max_kg"},
                "battery": {"max_wh", "approval_wh"}}[args["kind"]]
        limits = args["limits"]
        if not isinstance(limits, dict) or need - limits.keys():
            return f"limits에 {sorted(need)}가 있어야 합니다."
        numbers = {k: limits[k] for k in need}
    for k, v in numbers.items():
        if not _is_nonneg_int(v):
            return f"{k}는 0 이상의 정수여야 합니다: {v}"

    # 상식 검사: 「승인 필요」 기준은 「반입 불가」 기준보다 작아야 한다.
    # (근거 검사는 숫자가 문서에 있는지만 봐서, 100과 160의 자리를 바꿔 넣으면 못 잡았다)
    if "max_wh" in numbers and "approval_wh" in numbers and numbers["approval_wh"] >= numbers["max_wh"]:
        return (f"approval_wh({numbers['approval_wh']})는 max_wh({numbers['max_wh']})보다 작아야 합니다. "
                "승인 필요 기준과 반입 불가 기준이 바뀌지 않았는지 확인하세요.")

    for key in ("move_to_checked", "remove"):
        names = args.get(key) or []
        if not isinstance(names, list):
            return f"{key}는 물건 이름 목록이어야 합니다."
        wrong = [n for n in names if n not in item_names.get(tid, set())]
        if wrong:
            return f"{tid}의 짐에 없는 물건입니다: {wrong}"
    return None


def grounding_numbers(tool, args):
    """근거 검사를 할 (입력값 이름, 값) 목록."""
    if tool == "draw_chart":
        return [(k, v) for k, v in (args.get("limits") or {}).items() if k in _UNITS]
    return [(k, v) for k, v in args.items() if k in _UNITS]


def check_grounded(tool, args, retrieved_texts):
    """규정 숫자가 이번 실행에서 search_rules가 돌려준 청크에 있는지 확인한다.

    문제가 없으면 None, 있으면 오류 문장을 돌려준다. LLM이 한도를 지어내는 것을 막는다.
    """
    pairs = grounding_numbers(tool, args)
    if not pairs:
        return None
    text = "\n".join(retrieved_texts).replace(" ", "")
    missing = [f"{k}={v}" for k, v in pairs
               if not any(form.replace(" ", "") in text for form in _UNITS[k](v))]
    if missing:
        return ("규정을 먼저 검색하세요. 검색한 문서에서 찾을 수 없는 값: "
                + ", ".join(missing))
    return None


def _numbers_in(text):
    """「10,080g」, 「45,000원」, 「74.0Wh」처럼 단위가 붙은 숫자를 뽑는다(쉼표 제거)."""
    # 「10,080g으로」처럼 단위 뒤에 한글 조사가 붙어도 찾도록, 단위 뒤에 영어 글자만 아니면 된다
    # (\b를 쓰면 g와 「으」 사이를 경계로 보지 않아 놓친다 — 테스트로 발견한 버그)
    found = re.findall(r"(\d[\d,]*(?:\.\d+)?)\s*(?:g|원|Wh)(?![A-Za-z])", text)
    return {m.replace(",", "") for m in found}


def validate_final(answer, steps):
    """최종 답을 검사한다. 문제가 없으면 None, 있으면 오류 문장을 돌려준다.

    ① verdict가 정해진 네 값 중 하나인가
    ② 「가능 · 조치 필요 · 불가」라면 판정 도구를 한 번이라도 실행했는가
    ③ 답에 나온 g · 원 · Wh 숫자가 도구 결과에 있는가 (LLM이 직접 계산한 숫자 차단)
    """
    if not isinstance(answer, dict):
        return "answer는 JSON 객체여야 합니다."
    verdict = answer.get("verdict")
    if verdict not in VERDICTS:
        return f"verdict는 {sorted(VERDICTS)} 중 하나여야 합니다."
    ran = {s["tool"] for s in steps if s.get("status") == "실행"}
    if verdict != "판단 불가" and not (ran & JUDGE_TOOLS):
        return "판정 도구(check_weights, check_batteries, check_cabin_items)를 실행한 뒤에 판정하세요."

    text = " ".join([str(answer.get("summary", ""))] + [str(f) for f in answer.get("fixes", [])])
    observed = " ".join(s.get("observation_full", "") for s in steps if s.get("status") == "실행")
    observed_numbers = set()
    for n in re.findall(r"\d[\d,]*(?:\.\d+)?", observed):
        n = n.replace(",", "")
        observed_numbers.add(n)
        if n.endswith(".0"):
            observed_numbers.add(n[:-2])          # 74.0 → 74 도 같은 숫자로 본다
    unknown = sorted(n for n in _numbers_in(text) if n not in observed_numbers)
    if unknown:
        return ("도구 결과에 없는 숫자가 답에 있습니다: " + ", ".join(unknown)
                + ". 숫자는 도구 결과에 나온 값만 그대로 쓰세요.")
    return None
