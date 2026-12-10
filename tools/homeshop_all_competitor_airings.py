"""Audit concurrent offers for every internal 40/60-minute broadcast, regardless of product category."""
import base64
import gzip
import json
import re
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import polars as pl

from homeshop_concurrent_items import INTERNAL, OUT, PROJECT, union_seconds


PUBLIC = PROJECT / "data/external/public_202311_202610"
CHANNELS = {"GS홈쇼핑": "GS SHOP", "GSSHOP": "GS SHOP", "GS샵": "GS SHOP", "GS SHOP": "GS SHOP",
            "CJ온스타일": "CJ온스타일", "NS홈쇼핑": "NS홈쇼핑", "현대홈쇼핑": "현대홈쇼핑"}
FILES = ("schedule_recent", "hsmoa_products", "schedule_archive", "hmall_rank_schedule")
PRESS_FILES = ("home", "sales_episodes")
KST = timezone(timedelta(hours=9))
DAY = timedelta(days=1)
PLACEHOLDER = re.compile(r"(?:n_)?(?:히트상품)?(?:앵콜방송|재방송|방송종료|정파|방송준비중|상품준비중|상품미정|방송안내)(?:\d+부)?|[\d\W_]+", re.I)


def parse_kst(value):
    return datetime.fromisoformat(value).astimezone(KST).replace(tzinfo=None) if value else None


def observations():
    for r in pl.read_parquet(OUT / "경쟁사_상품시간구간.parquet").iter_rows(named=True):
        yield dict(channel=CHANNELS[r["channel"]], product=r["product"], start=r["item_start"], end=r["item_end"],
                   evidence="item_interval", external_group=r["MGROUP"], source_category=r["source_category"], price_krw=r["listed_krw"],
                   source_url=r["report_url"] or r["archive_url"], source_file=r["archive_url"],
                   source_pointer=f'{r["source_day"]}[{r["source_index"]}]')

    offers=pl.read_parquet(PUBLIC/"schedule_offers.parquet",columns=["source_file","source_line","GOODS_CODE"])
    groups=offers.join(pl.read_parquet(PUBLIC/"data/products.parquet",columns=["GOODS_CODE","MGROUP"]),
                       on="GOODS_CODE",how="left",validate="m:1").drop_nulls("MGROUP")
    group_lookup={(file,line):group for file,line,group in groups.select("source_file","source_line","MGROUP").iter_rows()}
    for stem in (*FILES, *PRESS_FILES):
        file=PUBLIC / (stem+".jsonl")
        with file.open(encoding="utf-8-sig") as source:
            for line_no,line in enumerate(source,1):
                r=json.loads(line)
                channel=r.get("native_channel")
                if stem in PRESS_FILES:
                    if r.get("medium")!="TV" or r.get("broadcast_status") not in {"announced","reported_aired"}:
                        continue
                    channel=r.get("company")
                if channel not in CHANNELS or r.get("time_precision")!="minute" or not r.get("product_name"):
                    continue
                start,end=parse_kst(r.get("broadcast_start")),parse_kst(r.get("broadcast_end"))
                if not start or (end and end<=start):
                    continue
                evidence="schedule_interval" if end else "schedule_start"
                if stem in PRESS_FILES and not end:
                    evidence="press_announced_start" if r["broadcast_status"]=="announced" else "press_aired_start"
                yield dict(channel=CHANNELS[channel],product=r["product_name"],start=start,end=end,
                           evidence=evidence,external_group=group_lookup.get((file.name,line_no)),source_category=None,
                           price_krw=r.get("listed_price_krw"),source_url=r["source_url"],source_file=file.name,
                           source_pointer=str(line_no))

    history_file=OUT/"홈쇼픽_교차확인.parquet"
    for row_no,r in enumerate(pl.read_parquet(history_file).iter_rows(named=True),1):
        if r["channel"] in CHANNELS:
            yield dict(channel=CHANNELS[r["channel"]],product=r["product"],start=parse_kst(r["broadcast_start"]),
                       end=None,evidence="history_start",external_group=None,source_category=r["category_path"],
                       price_krw=r["history_price_krw"],source_url=r["source_url"],source_file=history_file.name,
                       source_pointer=str(row_no))


def write_view(panel,mapping):
    slots=["BD_PRGM_ID","CHANNEL","BD_START_DT","BD_END_DT","GOODS_NAME","channels_evidenced",
           "channels_covered_entire_airing","item_channels_covered_entire_airing"]
    fields=["channel","product","start","end","evidence","source_url","source_file","source_pointer","external_group","source_category"]
    pool=mapping.select(fields).unique(maintain_order=True).with_row_index("index")
    details=mapping.join(pool.select("source_file","source_pointer","index"),on=["source_file","source_pointer"],validate="m:1")
    matches=defaultdict(list)
    for bid,index,minutes,same in details.select("BD_PRGM_ID","index","overlap_min","same_group").iter_rows():
        matches[bid].append([index,minutes,same])
    payload={"slots":panel.select(slots).rows(),"offers":pool.select(fields).rows(),"matches":matches}
    blob=gzip.compress(json.dumps(payload,ensure_ascii=False,default=str,separators=(",",":")).encode("utf-8"),mtime=0)
    template=Path(__file__).with_name("all_competitor_airings_view.html").read_text("utf-8")
    html=template.replace("__GZIP__",base64.b64encode(blob).decode("ascii"))
    (OUT/"전체실험_방송별_경쟁상품.html").write_text(html,encoding="utf-8")


def build():
    eligible=pl.read_parquet(INTERNAL/"stage2_broadcast_panel.parquet").filter(
        pl.col("CHANNEL").is_in(["LIVE","ONETV"]) & pl.col("EXPT_RUN_MTIME").is_in([40,60]))
    assert eligible["BD_PRGM_ID"].n_unique()==eligible.height
    index=defaultdict(list)
    for obs in observations():
        product=(obs["product"] or "").strip()
        if not product or PLACEHOLDER.fullmatch(re.sub(r"\s+","",product)):
            continue
        obs["product"]=product
        day=obs["start"].date()
        last=(obs["end"]-timedelta(microseconds=1)).date() if obs["end"] else day
        while day<=last:
            index[day].append(obs)
            day+=DAY
    pairs,summary=[],[]
    for row in eligible.select("BD_PRGM_ID","CHANNEL","BD_START_DT","BD_END_DT","MGROUP").iter_rows(named=True):
        s,e=row["BD_START_DT"],row["BD_END_DT"]
        duration=(e-s).total_seconds()
        assert duration>0
        intervals,items=defaultdict(list),defaultdict(list)
        channels,seen=set(),set()
        day=s.date()
        while day<=(e-timedelta(microseconds=1)).date():
            for obs in index.get(day,[]):
                pointer=(obs["source_file"],obs["source_pointer"])
                if pointer in seen:
                    continue
                seen.add(pointer)
                channel,kind=obs["channel"],obs["evidence"]
                start,end=obs["start"],obs["end"]
                if end:
                    a,b=max(start,s),min(end,e)
                    if a>=b:
                        continue
                    intervals[channel].append((a,b))
                    if kind=="item_interval":
                        items[channel].append((a,b))
                    minutes=(b-a).total_seconds()/60
                elif s<=start<e:
                    minutes=None
                else:
                    continue
                channels.add(channel)
                group=obs["external_group"]
                comparable=group is not None and (group!="OTHER" or row["MGROUP"] in {"HE","FO","FA","EL","BE"})
                pairs.append({"BD_PRGM_ID":row["BD_PRGM_ID"],**obs,"overlap_min":minutes,
                              "same_group":group==row["MGROUP"] if comparable else None})
            day+=DAY
        summary.append({**row,"channels_evidenced":len(channels),"channels_with_interval":len(intervals),
                        "channels_with_item_interval":len(items),
                        "channels_covered_entire_airing":sum(union_seconds(v)==duration for v in intervals.values()),
                        "item_channels_covered_entire_airing":sum(union_seconds(v)==duration for v in items.values()),
                        "coverage_status":"interval" if intervals else "start_only" if channels else "unknown"})
    mapping=pl.DataFrame(pairs,infer_schema_length=None)
    panel=pl.DataFrame(summary,infer_schema_length=None)
    assert panel["channels_evidenced"].max()<=4 and panel.height==eligible.height
    assert mapping["BD_PRGM_ID"].n_unique()==panel.filter(pl.col("channels_evidenced")>0).height
    mapping.write_parquet(OUT/"전체실험_경쟁상품_근거.parquet")
    panel.write_parquet(OUT/"전체실험_방송별_관측범위.parquet")
    products=pl.read_parquet(next((PROJECT/"data/raw").glob("*/data/products.parquet")),columns=["GOODS_CODE","GOODS_NAME"])
    names=eligible.select("BD_PRGM_ID","GOODS_CODE").join(products,on="GOODS_CODE",validate="m:1").select("BD_PRGM_ID","GOODS_NAME")
    write_view(panel.join(names,on="BD_PRGM_ID",validate="1:1"),mapping)
    for keys in [[],["CHANNEL"],["year"]]:
        f=panel.with_columns(pl.col("BD_START_DT").dt.year().alias("year"))
        metrics=[pl.len().alias("all"),(pl.col("channels_evidenced")>0).sum().alias("any"),
                 (pl.col("channels_with_interval")>0).sum().alias("interval"),
                 (pl.col("channels_with_item_interval")>0).sum().alias("item"),
                 (pl.col("channels_covered_entire_airing")==4).sum().alias("full4"),
                 (pl.col("item_channels_covered_entire_airing")==4).sum().alias("item_full4")]
        print((f.group_by(keys).agg(metrics).sort(keys) if keys else f.select(metrics)).to_dicts())


if __name__=="__main__":
    build()
