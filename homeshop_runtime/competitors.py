"""Find planning references in public broadcast records, using Korean local clock time."""

from datetime import datetime


# The internal catalog uses a product type followed by a synthetic SKU suffix.
# Only list related external types with an identified main product.
RELATED = {"청소용품": "청소·탈취", "스니커즈": "신발", "과일 세트": "과일 가공품"}
WINDOW_MINUTES = 60
MATCH_LABELS = {"product_and_time": "유사 품목·시간대", "product_only": "유사 품목",
                "category_and_time": "중분류·시간대 일치"}


def references(db, plan):
    start = datetime.fromisoformat(plan["starts_at"]) if plan["starts_at"] else None
    cutoff = start.isoformat(timespec="seconds") if start else plan["sale_date"][:10] + "T00:00:00"
    minute = start.hour * 60 + start.minute if start else None
    family = RELATED.get(plan["product"].rsplit(" ", 1)[0])
    rows = db.execute("""
        SELECT candidate_id,channel,starts_at,ends_at,report_title,schedule_title,benefit_terms,
               report_url,report_archive,schedule_archive,report_line,schedule_line,price_krw,family
        FROM competitor_promotion
        WHERE mgroup=? AND starts_at>=? AND ends_at<=? ORDER BY starts_at DESC,candidate_id
    """, (plan["category_code"], cutoff[:4] + "-01-01", cutoff + "+09:00"))
    ranked = []
    for row in rows:
        when = datetime.fromisoformat(row["starts_at"])
        distance = None
        if minute is not None:
            diff = abs(minute - (when.hour * 60 + when.minute))
            distance = min(diff, 1440 - diff)
        related = bool(family and row["family"] == family)
        near = distance is not None and distance <= WINDOW_MINUTES
        if related or near:
            match = "product_and_time" if related and near else "product_only" if related else "category_and_time"
            ranked.append(dict(row, clock_difference_minutes=distance, match=match, match_label=MATCH_LABELS[match]))
    priority = {"product_and_time": 0, "product_only": 1, "category_and_time": 2}
    if any(r["match"] != "category_and_time" for r in ranked):
        ranked = [r for r in ranked if r["match"] != "category_and_time"]
    ranked.sort(key=lambda r: (priority[r["match"]], r["clock_difference_minutes"] if r["match"] != "product_only" else 0))
    examples = []
    seen = set()
    for row in ranked:
        key = (row["channel"], row["schedule_title"], row["benefit_terms"])
        if key in seen:
            continue
        seen.add(key)
        examples.append(row)
        if len(examples) == 3:
            break
    return dict(broadcast_id=plan["broadcast_id"], category=plan["category_name"], before=cutoff,
                start_clock=start.strftime("%H:%M") if start else None, window_minutes=WINDOW_MINUTES,
                eligible_slots=len(ranked), examples=examples)
