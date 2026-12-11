"""차트 도구 draw_chart (SPEC.md 4장).

숫자는 여기서 새로 계산하지 않고 tools.py의 판정 도구 결과를 그대로 쓴다.
그래서 차트의 값과 판정 결과가 항상 같다.
"""
import matplotlib

matplotlib.use("Agg")  # 화면 없이 그림만 만든다 (Streamlit, 테스트에서 필요)
import matplotlib.pyplot as plt
from matplotlib import font_manager

from tools import check_batteries, check_weights

# 한글 글꼴: Windows(맑은 고딕) → Mac(애플고딕) → Streamlit Cloud(나눔고딕, packages.txt로 설치)
# 컴퓨터에 실제로 있는 글꼴 중 첫 번째 것을 쓴다.
_KOREAN_FONTS = ["Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR", "Noto Sans CJK TC"]
_installed = {f.name for f in font_manager.fontManager.ttflist}
plt.rcParams["font.family"] = next((f for f in _KOREAN_FONTS if f in _installed), "DejaVu Sans")
plt.rcParams["axes.unicode_minus"] = False  # 한글 글꼴에서 마이너스 기호가 깨지지 않게

OK_COLOR = "#4C78A8"      # 통과: 파랑
BAD_COLOR = "#E45756"     # 초과 · 불가: 빨강
WARN_COLOR = "#F2A541"    # 승인 필요: 주황
UNKNOWN_COLOR = "#BBBBBB"  # 정보 없음: 회색


def draw_chart(traveler_id, kind, limits, items=None):
    """여행자의 무게 또는 배터리 차트를 그려 matplotlib Figure를 돌려준다.

    입력
        kind="weight":  limits={"cabin_max_kg": 10, "checked_max_kg": 15}
            → 기내(휴대 + 개인) · 위탁 무게 막대와 각각의 한도선
        kind="battery": limits={"max_wh": 160, "approval_wh": 100}
            → 배터리별 Wh 막대와 100Wh · 160Wh 선
    반환
        matplotlib Figure (app.py에서 st.pyplot(fig)로 보여 준다.
        에이전트에게는 「chart_ok」만 관찰로 돌려준다.)
    한도 숫자는 search_rules로 찾은 값을 넘겨받는다.
    """
    if kind == "weight":
        return _weight_chart(traveler_id, limits, items)
    if kind == "battery":
        return _battery_chart(traveler_id, limits, items)
    raise ValueError("kind는 'weight' 또는 'battery'여야 합니다.")


def _weight_chart(traveler_id, limits, items):
    r = check_weights(traveler_id, limits["cabin_max_kg"], limits["checked_max_kg"],
                      fee_per_kg=0, items=items)
    names = ["기내 (휴대 + 개인)", "위탁"]
    values = [r["cabin"]["total_g"] / 1000, r["checked"]["total_g"] / 1000]
    lims = [r["cabin"]["limit_g"] / 1000, r["checked"]["limit_g"] / 1000]
    colors = [OK_COLOR if v <= lim else BAD_COLOR for v, lim in zip(values, lims)]

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(names, values, color=colors, width=0.5)
    for i, lim in enumerate(lims):  # 막대마다 자기 한도선
        ax.hlines(lim, i - 0.35, i + 0.35, colors="black", linestyles="--")
        ax.text(i + 0.37, lim, f"한도 {lim:g}kg", va="center", fontsize=9)
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, v, f"{v:,.2f}kg",
                ha="center", va="bottom", fontsize=10)
    ax.set_ylabel("무게 (kg)")
    ax.set_title(f"{traveler_id} 가방 무게와 한도 (빨강 = 초과)")
    ax.set_ylim(0, max(values + lims) * 1.2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def _battery_chart(traveler_id, limits, items):
    r = check_batteries(traveler_id, max_count=0, max_wh=limits["max_wh"],
                        approval_wh=limits["approval_wh"], items=items)
    names = [b["item"] for b in r["batteries"]]
    values = [b["wh"] or 0 for b in r["batteries"]]   # 정보 없음은 0 높이 + 글자로 표시
    color_of = {"가능": OK_COLOR, "승인 필요": WARN_COLOR, "반입 불가": BAD_COLOR,
                "정보 없음": UNKNOWN_COLOR}
    colors = [color_of[b["status"]] for b in r["batteries"]]

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(names, values, color=colors, width=0.5)
    for bar, b in zip(bars, r["batteries"]):
        label = "정보 없음" if b["wh"] is None else f"{b['wh']:g}Wh\n{b['status']}"
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), label,
                ha="center", va="bottom", fontsize=9)
    ax.axhline(limits["approval_wh"], color=WARN_COLOR, linestyle="--",
               label=f"{limits['approval_wh']}Wh 초과: 항공사 승인")
    ax.axhline(limits["max_wh"], color=BAD_COLOR, linestyle="--",
               label=f"{limits['max_wh']}Wh 초과: 반입 불가")
    ax.set_ylabel("용량 (Wh)")
    ax.set_title(f"{traveler_id} 보조배터리 용량")
    ax.set_ylim(0, max(values + [limits["max_wh"]]) * 1.3)
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig
