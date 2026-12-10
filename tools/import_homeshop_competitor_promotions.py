"""Import the 296 linked public slots and their original category labels into the serving DB."""

import json
from zipfile import ZipFile

import polars as pl

from import_public_schedule_snapshot import COMMIT


# Reviewed main products in the schedule titles. A gift in the Lavangba offer
# text (e.g. a bag bundled with sunglasses) does not determine product similarity.
SUBJECTS = [
    ("HO", "청소·탈취", ("변기클리너", "변기크리너", "탈취제")),
    ("HO", "세탁세제", ("캡슐세제", "시트세제")),
    ("HO", "생활 수납", ("압축파우치", "모듈 수납장")),
    ("HO", "구강 위생", ("칫솔",)),
    ("KI", "주방용품", ("프라이팬", "반달도마", "한수저")),
    ("EL", "주방가전", ("에스프레소 머신", "전동 그라인더")),
    ("FA", "신발", ("젤리슈즈",)),
    ("FA", "안경·선글라스", ("선글라스",)),
    ("FA", "겉옷", ("야상 자켓",)),
    ("FA", "속옷", ("브라팬티", "플레이텍스")),
    ("FO", "과일 가공품", ("블루베리 퓨레", "빌베리 NFC")),
    ("FO", "육류", ("양갈비",)),
    ("FO", "채소 음료", ("당근주스",)),
    ("HE", "건강식품", ("유산균", "비에날씬", "락토핏", "테라바이오틱스", "관절연골엔")),
]


def category(title, source, broad):
    for group, family, terms in SUBJECTS:
        if any(term in title for term in terms):
            return group, family
    if source == "미용" or broad == "화장품/미용":
        return "BE", None
    if source == "건강식품" and broad == "식품":
        return "HE", None
    if source == "가전" and broad == "디지털/가전":
        return "EL", None
    return None, None


def install(db, directory):
    data = pl.read_parquet(directory / "타사_프로모션_편성후보/타사_프로모션_편성후보_296.parquet")
    snapshot = directory.parent.parent / "external/source_snapshots/hdhs_public_schedule_20261124.zip"
    db.execute("""CREATE TABLE competitor_promotion (
        candidate_id TEXT PRIMARY KEY, company TEXT NOT NULL, channel TEXT NOT NULL, starts_at TEXT NOT NULL,
        ends_at TEXT NOT NULL, duration_minutes INTEGER NOT NULL, report_title TEXT NOT NULL,
        schedule_title TEXT NOT NULL, benefit_terms TEXT NOT NULL, title_check TEXT NOT NULL, price_krw INTEGER,
        segment_type TEXT, report_line INTEGER NOT NULL UNIQUE, schedule_line INTEGER NOT NULL UNIQUE,
        report_url TEXT NOT NULL, product_url TEXT, report_archive TEXT NOT NULL, report_day TEXT NOT NULL,
        report_index INTEGER NOT NULL, schedule_archive TEXT NOT NULL, schedule_day TEXT NOT NULL,
        schedule_index INTEGER NOT NULL, source_category TEXT, lavangba_category TEXT, mgroup TEXT, family TEXT
    )""")
    cols = ("후보_ID", "업체", "세부채널", "방송시작_KST", "방송종료_KST", "방송길이_분", "라방바_상품명",
            "편성표_상품명", "혜택_검색항목", "상품명_대조", "편성표_표시가_원", "라방바_편성유형", "라방바_JSONL_행",
            "편성표_JSONL_행", "라방바_보고서_URL", "편성표_상품_URL", "라방바_아카이브_URL", "라방바_날짜키",
            "라방바_배열인덱스", "편성표_아카이브_URL", "편성표_날짜키", "편성표_배열인덱스")
    rows = []
    with ZipFile(snapshot) as archive:
        if archive.comment.decode() != COMMIT:
            raise ValueError("Unexpected public source revision")
        members = {n.partition("/")[2]: n for n in archive.namelist()}
        months = {}
        for r in data.iter_rows(named=True):
            day = r["라방바_날짜키"]
            path = "lavangba/data/" + day[:6] + ".json"
            if path not in months:
                months[path] = json.loads(archive.read(members[path]))
            original = months[path][day][r["라방바_배열인덱스"]]
            if (original["item_name"], original["link"]) != (r["라방바_상품명"], r["라방바_보고서_URL"]):
                raise ValueError(f"Source pointer mismatch for {r['후보_ID']}")
            source, broad = original.get("category") or None, original.get("lavangba_category") or None
            group, family = category(r["편성표_상품명"], source, broad)
            for field in ("방송시작_KST", "방송종료_KST"):
                r[field] = r[field].isoformat()
            rows.append((*[r[key] for key in cols], source, broad, group, family))
    if len(rows) != 296:
        raise ValueError("Expected 296 public slots")
    db.executemany("INSERT INTO competitor_promotion VALUES (" + ",".join("?" for _ in rows[0]) + ")", rows)
    db.execute("CREATE INDEX competitor_group_time ON competitor_promotion(mgroup,starts_at)")
