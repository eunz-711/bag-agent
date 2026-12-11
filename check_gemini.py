"""Gemini API 키가 동작하는지 확인하는 짧은 테스트.

실행: python check_gemini.py
- .streamlit/secrets.toml의 GEMINI_API_KEY를 읽는다 (키는 화면에 출력하지 않는다).
- 쓸 수 있는 모델 목록에서 flash 모델을 골라 「안녕」을 보내 본다.
"""
import re
import sys
import tomllib
from pathlib import Path

from google import genai

SECRETS = Path(__file__).parent / ".streamlit" / "secrets.toml"


def load_key():
    if not SECRETS.exists():
        sys.exit("❌ .streamlit/secrets.toml 파일이 없습니다. 파일 이름과 위치를 확인하세요.")
    with open(SECRETS, "rb") as f:
        data = tomllib.load(f)
    key = data.get("GEMINI_API_KEY", "")
    if not key or "붙여" in key:
        sys.exit("❌ secrets.toml에 GEMINI_API_KEY 값이 없습니다. 따옴표 안에 키를 넣었는지 확인하세요.")
    print(f"✅ 키를 읽었습니다 (앞 3글자: {key[:3]}..., 길이 {len(key)}자)")
    return key


def _version(name):
    """모델 이름에서 버전 숫자를 뽑는다. 예: gemini-3.5-flash → 3.5"""
    m = re.search(r"gemini-(\d+(?:\.\d+)?)", name)
    return float(m.group(1)) if m else 0.0


def candidate_models(client):
    """generateContent를 쓸 수 있는 flash 모델을 최신 버전부터 줄 세운다.

    lite가 아닌 모델을 먼저, 그다음 lite 모델. 미리보기 · 실험용 · 이미지 · 음성 모델은 뺀다.
    """
    names = []
    for m in client.models.list():
        actions = getattr(m, "supported_actions", None) or []
        if "generateContent" in actions:
            names.append(m.name.replace("models/", ""))
    skip = ("image", "tts", "audio", "live", "exp", "preview", "thinking")
    flash = [n for n in names if "flash" in n and not any(s in n for s in skip)]
    flash.sort(key=lambda n: ("lite" in n, -_version(n)))
    return flash


def main():
    key = load_key()
    client = genai.Client(api_key=key)

    # python check_gemini.py gemini-3.5-flash-lite 처럼 모델 이름을 직접 줄 수도 있다
    if len(sys.argv) > 1:
        candidates = [sys.argv[1]]
    else:
        candidates = candidate_models(client)
        print(f"✅ 시도할 flash 모델 (최신 순): {candidates[:5]}")
    if not candidates:
        sys.exit("❌ 쓸 수 있는 flash 모델을 찾지 못했습니다.")

    last_error = ""
    for model in candidates[:5]:
        print(f"… {model} 에게 「안녕」을 보내는 중")
        try:
            reply = client.models.generate_content(model=model, contents="안녕! 한 문장으로 인사해 줘.")
        except Exception as e:  # 오류 내용을 보여 준다 (키는 들어 있지 않음)
            last_error = str(e)
            if "NOT_FOUND" in last_error or "404" in last_error:
                print(f"   → {model}은(는) 지금 쓸 수 없는 모델입니다. 다음 모델로 넘어갑니다.")
                continue
            break
        print("✅ 성공! Gemini의 답:", reply.text.strip())
        print(f"\n→ 에이전트에서 쓸 모델 이름: {model}")
        return

    print("❌ 호출 실패:", last_error[:500])
    if "401" in last_error or "UNAUTHENTICATED" in last_error:
        print("→ 인증 문제입니다. 키를 정확히 복사했는지, google-genai가 최신인지 확인하세요.")
    elif "403" in last_error or "PERMISSION_DENIED" in last_error:
        print("→ 이 계정 · 프로젝트는 무료 등급을 쓸 수 없습니다. 개인 Gmail 계정으로 키를 만드세요.")
    elif "429" in last_error or "RESOURCE_EXHAUSTED" in last_error:
        print("→ 무료 사용 한도를 넘었습니다. 잠시 뒤 다시 해 보세요.")
    sys.exit(1)


if __name__ == "__main__":
    main()
