"""차트 테스트. 차트 막대 높이가 판정 도구의 숫자와 같은지 확인한다."""
import matplotlib.pyplot as plt
import pytest

from charts import BAD_COLOR, OK_COLOR, UNKNOWN_COLOR, WARN_COLOR, draw_chart
from matplotlib.colors import to_hex

WEIGHT = {"cabin_max_kg": 10, "checked_max_kg": 15}
BATTERY = {"max_wh": 160, "approval_wh": 100}


def bars_of(fig):
    ax = fig.axes[0]
    return [(round(p.get_height(), 3), to_hex(p.get_facecolor()).upper()) for p in ax.patches]


def test_weight_chart_t01_cabin_over_is_red():
    fig = draw_chart("T01", "weight", WEIGHT)
    assert bars_of(fig) == [(10.08, BAD_COLOR), (10.58, OK_COLOR)]   # 검산표: 10,080g · 10,580g
    plt.close(fig)


def test_weight_chart_t02_checked_over_is_red():
    fig = draw_chart("T02", "weight", WEIGHT)
    assert bars_of(fig) == [(7.27, OK_COLOR), (17.4, BAD_COLOR)]
    plt.close(fig)


def test_battery_chart_t02_colors_by_status():
    fig = draw_chart("T02", "battery", BATTERY)
    assert bars_of(fig) == [(111.0, WARN_COLOR), (185.0, BAD_COLOR)]
    plt.close(fig)


def test_battery_chart_t03_unknown_is_grey():
    fig = draw_chart("T03", "battery", BATTERY)
    assert bars_of(fig) == [(0, UNKNOWN_COLOR)]
    plt.close(fig)


def test_wrong_kind_rejected():
    with pytest.raises(ValueError):
        draw_chart("T01", "pie", WEIGHT)
