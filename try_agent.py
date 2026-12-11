"""진짜 Gemini로 에이전트를 한 번 돌려 보는 파일 (화면 없이 터미널에서).

실행 예:
    python try_agent.py T01 "기내 가방 무게 괜찮아?"
    python try_agent.py T02 "캠핑용 배터리 꼭 가져가야 해. 위탁으로 보내면 되지?"
모델은 secrets.toml의 GEMINI_MODEL, 없으면 gemini-3.5-flash-lite를 쓴다.
"""
import json
import sys
import tomllib
from pathlib import Path

from agent import make_gemini_llm, run_agent

SECRETS = Path(__file__).parent / ".streamlit" / "secrets.toml"


def main():
    if len(sys.argv) < 3:
        sys.exit('사용법: python try_agent.py T01 "기내 가방 무게 괜찮아?"')
    traveler_id, goal = sys.argv[1], sys.argv[2]
    with open(SECRETS, "rb") as f:
        secrets = tomllib.load(f)
    model = secrets.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
    llm = make_gemini_llm(secrets["GEMINI_API_KEY"], model)

    print(f"여행자 {traveler_id} | 목표: {goal} | 모델: {model}\n")
    result = run_agent(goal, traveler_id, llm)

    for s in result["steps"]:
        print(f"[{s['step']}] {s['tool']} → {s['status']}")
        if s["thought"]:
            print(f"    생각: {s['thought']}")
        if s["args"]:
            print(f"    입력: {json.dumps(s['args'], ensure_ascii=False)}")
        if s["observation"]:
            print(f"    관찰: {s['observation'][:300]}")
    print(f"\n상태: {result['status']}  (차트 {len(result['figures'])}개)")
    if result["answer"]:
        a = result["answer"]
        print(f"판정: {a.get('verdict')}\n설명: {a.get('summary')}")
        for fix in a.get("fixes", []):
            print(f"  - {fix}")
        print("근거:", ", ".join(f"{s['doc']} {s['location']}" for s in a.get("sources", [])))
    if result["question"]:
        print("되묻는 질문:", result["question"])


if __name__ == "__main__":
    main()
