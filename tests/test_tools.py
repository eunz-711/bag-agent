"""판정 도구 테스트. 기대값은 기내짐_검산표.xlsx의 값이다.

규정 숫자는 테스트에서만 직접 넣는다(앱에서는 search_rules가 찾은 값을 쓴다).
"""
import pandas as pd
import pytest

from tools import check_batteries, check_cabin_items, check_weights

# 규정 문서에 있는 값 (검산표 「규정」 시트와 같음)
W = dict(cabin_max_kg=10, checked_max_kg=15, fee_per_kg=15000, checked_hard_max_kg=32)
B = dict(max_count=2, max_wh=160, approval_wh=100)
L = dict(max_ml=100, max_total_ml=1000, lighter_max=1)


# ---------- check_weights (검산표 「무게판정」 · 「시나리오」 시트) ----------

def test_weights_t01():
    r = check_weights("T01", **W)
    assert r["bags"] == {"휴대": 8380, "개인": 1700, "위탁": 10580}
    assert r["cabin"]["total_g"] == 10080
    assert r["cabin"]["over_g"] == 80
    assert r["cabin"]["ok"] is False
    assert r["checked"]["fee"] == 0


def test_weights_t02_fee():
    r = check_weights("T02", **W)
    assert r["cabin"]["total_g"] == 7270
    assert r["checked"]["total_g"] == 17400
    assert r["checked"]["over_g"] == 2400
    assert r["checked"]["fee"] == 45000      # 2.4kg → 3kg으로 올림
    assert r["checked"]["hard_ok"] is True


def test_weights_t03():
    r = check_weights("T03", **W)
    assert r["cabin"]["total_g"] == 5850
    assert r["checked"]["total_g"] == 0


def test_scenario_t01_move_liquids():
    r = check_weights("T01", **W, move_to_checked=["스킨(150ml 용기)", "렌즈 세척액"])
    assert r["cabin"]["total_g"] == 9740
    assert r["cabin"]["ok"] is True
    assert r["checked"]["total_g"] == 10920


def test_scenario_t02_remove_camping_battery():
    r = check_weights("T02", **W, remove=["캠핑용 배터리"])
    assert r["checked"]["total_g"] == 16200
    assert r["checked"]["fee"] == 30000


def test_battery_cannot_move_to_checked():
    r = check_weights("T01", **W, move_to_checked=["보조배터리 C"])
    assert r["cannot_move"] == ["보조배터리 C"]
    assert r["cabin"]["total_g"] == 10080    # 무게는 그대로


def test_unknown_traveler_rejected():
    with pytest.raises(ValueError):
        check_weights("T09", **W)


def test_cabin_exactly_limit_is_ok():
    items = pd.DataFrame([
        {"traveler_id": "X", "bag": "휴대", "category": "의류", "item": "옷",
         "qty": 1, "weight_g": 10000, "volume_ml": None, "mah": None, "voltage_mv": None},
    ])
    r = check_weights("X", **W, items=items)
    assert r["cabin"]["ok"] is True          # 정확히 10,000g은 통과


# ---------- check_batteries (검산표 「짐목록」 · 「배터리 · 액체」 시트) ----------

def test_batteries_t01_count_over():
    r = check_batteries("T01", **B)
    assert [b["wh"] for b in r["batteries"]] == [74.0, 37.0, 37.0]
    assert all(b["status"] == "가능" for b in r["batteries"])
    assert r["count"] == 3
    assert r["count_over"] == 1


def test_batteries_t02_approval_and_banned():
    r = check_batteries("T02", **B)
    by_item = {b["item"]: b for b in r["batteries"]}
    assert by_item["대용량 보조배터리"]["wh"] == 111.0
    assert by_item["대용량 보조배터리"]["status"] == "승인 필요"
    assert by_item["캠핑용 배터리"]["wh"] == 185.0
    assert by_item["캠핑용 배터리"]["status"] == "반입 불가"
    assert by_item["캠핑용 배터리"]["in_checked"] is True
    assert r["count_over"] == 0


def test_batteries_t03_unknown():
    r = check_batteries("T03", **B)
    assert r["batteries"][0]["status"] == "정보 없음"
    assert r["batteries"][0]["wh"] is None   # 0Wh로 보고 「가능」이라고 하면 안 됨


# ---------- check_cabin_items (검산표 「배터리 · 액체」 시트) ----------

def test_cabin_items_t01():
    r = check_cabin_items("T01", **L)
    over = {x["item"]: x["volume_ml"] for x in r["liquids"]["over_items"]}
    assert over == {"스킨(150ml 용기)": 150, "렌즈 세척액": 120}
    ok_names = [x["item"] for x in r["liquids"]["ok_items"]]
    assert "클렌징폼" in ok_names            # 정확히 100ml는 통과
    assert r["liquids"]["ok_total_ml"] == 150
    assert r["liquids"]["total_ok"] is True
    assert r["lighters"]["count"] == 1
    assert r["lighters"]["in_checked"] == ["라이터"]
    assert r["lighters"]["ok"] is False      # 위탁에 든 라이터는 위반


def test_cabin_items_t02_shampoo_not_counted():
    r = check_cabin_items("T02", **L)
    assert r["liquids"]["over_items"] == []
    assert r["liquids"]["ok_total_ml"] == 50


def test_cabin_items_t03_unknown_perfume():
    r = check_cabin_items("T03", **L)
    assert r["liquids"]["unknown_items"] == ["향수(용량 모름)"]
    assert r["lighters"]["ok"] is True
