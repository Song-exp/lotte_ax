"""Build a same-minute competition pilot from the pinned public archive and internal LIVE panel."""

import argparse
import json
from collections import defaultdict
from datetime import datetime, time, timedelta
from pathlib import Path
from zipfile import ZipFile

import polars as pl

from import_public_schedule_snapshot import COMMIT


PROJECT = Path(__file__).resolve().parents[1]
INTERNAL = PROJECT / "data/processed/homeshop"
OUT = INTERNAL / "동시간대_경쟁편성"
CHANNELS = {"CJ온스타일", "GS홈쇼핑", "현대홈쇼핑", "NS홈쇼핑"}
CATEGORY = {"건강식품":"HE", "일반식품":"FO", "의류":"FA", "언더웨어":"FA", "가전":"EL", "미용":"BE"}
# These categories are distinct from all five pilot groups. Mixed categories stay unknown.
OTHER = {"보험", "여행", "렌터카"}
FIRST = datetime(2026,6,1)
END = datetime(2026,11,1)
DAY = timedelta(days=1)


def times(day, record):
    def clock(key):
        h,m = map(int,record[key].split(":"))
        if not (0 <= h < 24 and 0 <= m < 60) and (h,m) != (24,0):
            raise ValueError(key)
        return day + timedelta(hours=h,minutes=m)
    try:
        bs,be,s,e = [clock(k) for k in ("broadcast_start","broadcast_end","item_start","item_end")]
        if be < bs:
            be += DAY
        if s < bs:
            s += DAY
        if e < s:
            e += DAY
        if not bs <= s < e <= be or (e-s).total_seconds() != 60*record["item_duration_min"]:
            return None
        if record["type"] not in {"단순","복합"}:
            return None
        # A single representative row covering an entire multi-item programme is not airtime evidence.
        if record["type"]=="복합" and s==bs and e==be:
            return None
        return s,e
    except (TypeError,ValueError,KeyError,AttributeError):
        return None


def read_items(archive):
    items, seen = [], set()
    with ZipFile(archive) as z:
        if z.comment.decode() != COMMIT:
            raise ValueError("Unexpected archive revision")
        for month in range(6,11):
            name = f"lavangba/data/2026{month:02}.json"
            path = next(s for s in z.namelist() if s.endswith("/"+name))
            for date, records in json.loads(z.read(path)).items():
                day = datetime.strptime(date,"%Y%m%d")
                for i,r in enumerate(records):
                    if r["channel"] not in CHANNELS or not r.get("item_name"):
                        continue
                    interval = times(day,r)
                    if not interval:
                        continue
                    s,e = interval
                    key = (r["channel"],s,e,r["item_name"],r.get("category"),r.get("link"))
                    if key in seen:
                        continue
                    seen.add(key)
                    cat = r.get("category") or None
                    items.append(dict(channel=r["channel"],item_start=s,item_end=e,source_category=cat,
                        MGROUP=CATEGORY.get(cat,"OTHER" if cat in OTHER else None),source_segment_type=r["type"],
                        product=r["item_name"],brand=r.get("brand_display") or None,
                        listed_krw=r["price"] if isinstance(r.get("price"),int) and r["price"]>0 else None,
                        report_url=r.get("link"),archive_url=f"https://raw.githubusercontent.com/hdmzp/hdhs/{COMMIT}/{name}",
                        source_day=date,source_index=i))
    return items


def union_seconds(intervals):
    end,seconds = None,0
    for a,b in sorted(intervals):
        if end is None or a>end:
            end=a
        if b>end:
            seconds+=(b-end).total_seconds()
            end=b
    return seconds


def match_broadcasts(items):
    by_date = defaultdict(list)
    for r in items:
        by_date[r["item_start"].date()].append(r)
        if r["item_end"].date()!=r["item_start"].date():
            by_date[r["item_end"].date()].append(r)
    raw = next((PROJECT/"data/raw").glob("*/data/products.parquet"))
    products = pl.read_parquet(raw,columns=["GOODS_CODE","GOODS_NAME"])
    panel = (pl.read_parquet(INTERNAL/"stage2_broadcast_panel.parquet")
             .filter((pl.col("CHANNEL")=="LIVE") & (pl.col("BD_START_DT")>=FIRST) & (pl.col("BD_START_DT")<END)
                     & pl.col("MGROUP").is_in(sorted(set(CATEGORY.values()))))
             .select("BD_PRGM_ID","GOODS_CODE","MGROUP","CATEGORY_NM","BD_START_DT","BD_END_DT",
                     "registered_benefit","DC_SAVU_RATE","VIEWER_CNT","ORDER_COUNT","LIVE_YN")
             .join(products,on="GOODS_CODE",how="left",validate="m:1"))
    details,summary = [],[]
    for r in panel.iter_rows(named=True):
        s,e = r["BD_START_DT"],r["BD_END_DT"]
        if e<=s:
            raise ValueError(r["BD_PRGM_ID"])
        day=datetime.combine(s.date(),time())
        observed=defaultdict(list)
        overlap,channels=[],set()
        seen=set()
        while day<e:
            for o in by_date[day.date()]:
                key=(o["source_day"],o["source_index"])
                if key in seen:
                    continue
                seen.add(key)
                a,b=max(s,o["item_start"]),min(e,o["item_end"])
                if a>=b or not o["MGROUP"]:
                    continue
                observed[o["channel"]].append((a,b))
                if r["MGROUP"]==o["MGROUP"]:
                    channels.add(o["channel"])
                    overlap.append((a,b))
                    details.append(dict(BD_PRGM_ID=r["BD_PRGM_ID"],internal_name=r["GOODS_NAME"],CATEGORY_NM=r["CATEGORY_NM"],
                        internal_start=s,internal_end=e,channel=o["channel"],product=o["product"],source_category=o["source_category"],
                        item_start=o["item_start"],item_end=o["item_end"],overlap_minutes=(b-a).total_seconds()/60,
                        listed_krw=o["listed_krw"],report_url=o["report_url"],archive_url=o["archive_url"],
                        source_day=o["source_day"],source_index=o["source_index"]))
            day+=DAY
        seconds=(e-s).total_seconds()
        full=sum(union_seconds(segments)==seconds for segments in observed.values())
        covered=union_seconds(overlap)
        state="observed_match" if overlap else "observed_no_match" if full==len(CHANNELS) else "unknown"
        summary.append(dict(**r,competition_status=state,fully_classified_channels=full,
                            channels_with_match=len(channels),observed_overlap_min=covered/60 if state!="unknown" else None,
                            observed_overlap_share=covered/seconds if state!="unknown" else None))
    return pl.DataFrame(details,infer_schema_length=None),pl.DataFrame(summary,infer_schema_length=None)


def check_public_histories():
    """Small, date-bounded transcription of public product histories checked 2026-11-24."""
    histories=[
        ("gsshop","1137188840","GS SHOP","닥터파이토 파이토블락 코엔삼백초 삼백초추출물 LHF618",
         "식품 › 건강식품 › 개별인정 건강식품",459000,["21 19:35","31 06:00"]),
        ("gsmyshop","1113512049","GS MY SHOP","질경이 비건 여성청결제 모닝 폼 워시 GS 특별세트",
         "뷰티 › 바디케어 › 여성청결제",51120,["12 06:36","16 00:58","26 03:12"]),
        ("cjmallplus","2094184890","CJ온스타일 플러스","26FW 남성 트리코트 본딩 팬츠 3종",
         "의류 › 남성의류 › 캐주얼 바지",239000,["17 00:55","17 01:55","17 02:45","17 03:35","17 04:15","23 20:45"]),
    ]
    lookup={}
    ids={r[1] for r in histories}
    path=PROJECT/"data/external/public_202311_202610/schedule_recent.jsonl"
    for line_no,line in enumerate(path.open(encoding="utf-8-sig"),1):
        if not any(i in line for i in ids):
            continue
        r=json.loads(line)
        for i in ids:
            if i in (r.get("product_url") or ""):
                lookup[i,r["native_channel"],r["broadcast_start"]] = (r,line_no)
    rows=[]
    for slug,sku,channel,product,cat,price,dates in histories:
        for value in dates:
            day,clock=value.split()
            start="2026-10-"+day+"T"+clock+":00+09:00"
            archive,line=lookup.get((sku,channel,start),({},None))
            rows.append(dict(product_id=sku,channel=channel,product=product,category_path=cat,
                broadcast_start=start,history_price_krw=price,archive_price_krw=archive.get("listed_price_krw"),
                archive_broadcast_end=archive.get("broadcast_end"),archive_url=archive.get("source_url"),
                archive_jsonl_line=line,source_url=f"https://homeshopick.com/products/{slug}/{sku}"))
    return pl.DataFrame(rows)


def write_view(pairs,panel):
    fields=["BD_PRGM_ID","internal_start","internal_end","internal_name","CATEGORY_NM","channel","item_start",
            "item_end","product","overlap_minutes","report_url","archive_url"]
    rows=pairs.sort(["internal_start","BD_PRGM_ID","channel","item_start"]).select(fields).rows()
    groups=(panel.filter((pl.col("fully_classified_channels")==4)&(pl.col("VIEWER_CNT")>0)
                         &pl.col("registered_benefit").is_in(["coupon","none"]))
            .group_by("competition_status","registered_benefit")
            .agg(pl.len().alias("count"),pl.col("ORDER_COUNT").sum(),pl.col("VIEWER_CNT").sum()))
    template=Path(__file__).with_name("concurrent_items_view.html").read_text(encoding="utf-8")
    payload=dict(rows=rows,counts=dict(panel.group_by("competition_status").len().rows()),n=panel.height,
                 groups=groups.to_dicts())
    data=json.dumps(payload,ensure_ascii=False,default=str,separators=(",",":")).replace("<","\\u003c")
    (OUT/"동시편성_탐색기.html").write_text(template.replace("__MATCH_DATA__",data),encoding="utf-8")


def main(archive):
    items=read_items(archive)
    pairs, panel=match_broadcasts(items)
    OUT.mkdir(parents=True,exist_ok=True)
    pl.DataFrame(items,infer_schema_length=None).write_parquet(OUT/"경쟁사_상품시간구간.parquet")
    pairs.write_parquet(OUT/"동시편성_상품쌍.parquet")
    panel.write_parquet(OUT/"내부방송_동시편성.parquet")
    histories=check_public_histories()
    histories.write_parquet(OUT/"홈쇼픽_교차확인.parquet")
    write_view(pairs,panel)
    print("new source sample",histories.height,"confirmed same start",histories["archive_jsonl_line"].count())
    print("source segments",len(items),"product pairs",pairs.height,"internal panel",panel.height)
    print(panel.group_by("competition_status").len().to_dicts())
    print("complete coverage comparison",panel.filter((pl.col("fully_classified_channels")==4)&(pl.col("VIEWER_CNT")>0))
          .group_by("competition_status","registered_benefit")
          .agg(pl.len().alias("episodes"),pl.col("ORDER_COUNT").sum(),pl.col("VIEWER_CNT").sum())
          .sort("competition_status","registered_benefit").to_dicts())
    print("example",pairs.filter((pl.col("overlap_minutes")>=15)&(pl.col("CATEGORY_NM")=="뷰티"))
          .sort("internal_start").head(1).to_dicts())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    main(parser.parse_args().archive)
