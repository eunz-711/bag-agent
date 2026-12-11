"""기내 짐 판단 에이전트의 판정 도구 (SPEC.md 4장).

규정 숫자(10kg, 160Wh, 100ml 등)는 이 파일에 적지 않는다.
에이전트가 search_rules로 찾은 값을 매개변수로 넘겨 준다.
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
CABIN_BAGS = ["휴대", "개인"]          # 기내에 들고 타는 가방
NO_CHECKED = ["보조배터리", "라이터"]  # 위탁으로 옮길 수 없는 물건


def load_items():
    """data/items.csv를 읽는다. 빈칸은 NaN(정보 없음)으로 남겨 둔다."""
    return pd.read_csv(DATA_DIR / "items.csv", encoding="utf-8")


def _traveler_items(traveler_id, items=None):
    """여행자 한 명의 짐만 골라 돌려준다. 없는 여행자면 오류를 낸다."""
    if items is None:
        items = load_items()
    mine = items[items["traveler_id"] == traveler_id].copy()
    if mine.empty:
        raise ValueError(f"데이터에 없는 여행자입니다: {traveler_id}")
    return mine


def check_weights(traveler_id, cabin_max_kg, checked_max_kg, fee_per_kg,
                  checked_hard_max_kg=None, move_to_checked=None, remove=None,
                  items=None):
    """가방별 무게를 더하고 기내 · 위탁 한도와 비교해 초과 요금을 계산한다.

    입력
        traveler_id: 여행자 번호 (예: "T01")
        cabin_max_kg: 기내 무게 한도(kg), checked_max_kg: 위탁 무료 한도(kg)
        fee_per_kg: 초과 1kg당 요금(원), checked_hard_max_kg: 위탁 가방 최대 무게(kg)
        move_to_checked: 위탁으로 옮겨 볼 물건 이름 목록
        remove: 빼 볼 물건 이름 목록
    반환
        {"bags": {휴대, 개인, 위탁}, "cabin": {...}, "checked": {...},
         "moved": [...], "removed": [...], "cannot_move": [...]}
    무게는 모두 g 정수로 계산한다.
    """
    mine = _traveler_items(traveler_id, items)
    move_to_checked = move_to_checked or []
    remove = remove or []

    for name in move_to_checked + remove:
        if name not in mine["item"].values:
            raise ValueError(f"{traveler_id}의 짐에 없는 물건입니다: {name}")

    # 빼 보기
    removed = [n for n in remove]
    mine = mine[~mine["item"].isin(remove)]

    # 위탁으로 옮겨 보기 (보조배터리 · 라이터는 옮기지 않음)
    cannot_move, moved = [], []
    for name in move_to_checked:
        category = mine.loc[mine["item"] == name, "category"].iloc[0]
        if category in NO_CHECKED:
            cannot_move.append(name)
        else:
            mine.loc[mine["item"] == name, "bag"] = "위탁"
            moved.append(name)

    mine["total_g"] = mine["qty"] * mine["weight_g"]
    by_bag = mine.groupby("bag")["total_g"].sum()
    bags = {bag: int(by_bag.get(bag, 0)) for bag in ["휴대", "개인", "위탁"]}

    cabin_total = bags["휴대"] + bags["개인"]
    cabin_limit = cabin_max_kg * 1000
    checked_total = bags["위탁"]
    checked_limit = checked_max_kg * 1000
    checked_over = max(0, checked_total - checked_limit)
    fee = (checked_over + 999) // 1000 * fee_per_kg   # 1kg 미만은 올림

    hard_ok = None
    if checked_hard_max_kg is not None:
        hard_ok = checked_total <= checked_hard_max_kg * 1000

    return {
        "bags": bags,
        "cabin": {"total_g": cabin_total, "limit_g": cabin_limit,
                  "over_g": max(0, cabin_total - cabin_limit),
                  "ok": cabin_total <= cabin_limit},
        "checked": {"total_g": checked_total, "limit_g": checked_limit,
                    "over_g": checked_over, "fee": fee, "hard_ok": hard_ok},
        "moved": moved, "removed": removed, "cannot_move": cannot_move,
    }


def check_batteries(traveler_id, max_count, max_wh, approval_wh, items=None):
    """보조배터리마다 Wh를 계산하고 용량 · 개수 · 위탁 여부를 판정한다.

    입력
        max_count: 1인당 최대 개수, max_wh: 1개당 최대 Wh,
        approval_wh: 이 값을 넘으면 항공사 승인 필요
    반환
        {"batteries": [{item, bag, wh, status, in_checked}], "count", "count_over"}
        status는 「가능」, 「승인 필요」, 「반입 불가」, 「정보 없음」 중 하나
    Wh 판정은 mah × voltage_mv를 정수로 비교한다(3.7 같은 소수를 곱하지 않음).
    """
    mine = _traveler_items(traveler_id, items)
    bat = mine[mine["category"] == "보조배터리"].reset_index(drop=True)

    known = (bat["mah"].notna() & bat["voltage_mv"].notna()).to_numpy()
    mah = bat["mah"].fillna(0).astype("int64").to_numpy()
    mv = bat["voltage_mv"].fillna(0).astype("int64").to_numpy()
    product = mah * mv                      # 74Wh → 74,000,000 (정수)

    status = np.where(product > max_wh * 1_000_000, "반입 불가",
             np.where(product > approval_wh * 1_000_000, "승인 필요", "가능"))
    status = np.where(known, status, "정보 없음")

    batteries = []
    for i, row in bat.iterrows():
        batteries.append({
            "item": row["item"],
            "bag": row["bag"],
            "wh": round(product[i] / 1_000_000, 1) if known[i] else None,
            "status": str(status[i]),
            "in_checked": row["bag"] == "위탁",
        })

    count = int(bat["qty"].sum())
    return {"batteries": batteries, "count": count,
            "count_over": max(0, count - max_count)}


def check_cabin_items(traveler_id, max_ml, max_total_ml, lighter_max, items=None):
    """기내 액체의 용기 용량 · 합계와 라이터의 개수 · 위치를 판정한다.

    입력
        max_ml: 기내 액체 용기 1개 최대 용량(ml), max_total_ml: 기내 액체 합계 최대(ml)
        lighter_max: 1인당 라이터 최대 개수
    반환
        {"liquids": {over_items, unknown_items, ok_items, ok_total_ml, total_ok},
         "lighters": {count, in_checked, ok}}
    용량은 남은 양이 아니라 용기에 적힌 용량(volume_ml)으로 판정한다.
    """
    mine = _traveler_items(traveler_id, items)

    liquids = mine[(mine["category"] == "액체") & (mine["bag"].isin(CABIN_BAGS))]
    unknown = liquids[liquids["volume_ml"].isna()]
    known = liquids[liquids["volume_ml"].notna()]
    over = known[known["volume_ml"] > max_ml]
    ok = known[known["volume_ml"] <= max_ml]
    ok_total = int((ok["volume_ml"] * ok["qty"]).sum())

    lighters = mine[mine["category"] == "라이터"]
    lighter_count = int(lighters["qty"].sum())
    lighter_in_checked = lighters.loc[lighters["bag"] == "위탁", "item"].tolist()

    return {
        "liquids": {
            "over_items": [{"item": r["item"], "volume_ml": int(r["volume_ml"])}
                           for _, r in over.iterrows()],
            "unknown_items": unknown["item"].tolist(),
            "ok_items": [{"item": r["item"], "volume_ml": int(r["volume_ml"])}
                         for _, r in ok.iterrows()],
            "ok_total_ml": ok_total,
            "total_ok": ok_total <= max_total_ml,
        },
        "lighters": {
            "count": lighter_count,
            "in_checked": lighter_in_checked,
            "ok": lighter_count <= lighter_max and not lighter_in_checked,
        },
    }
