"""Read public hdmzp/hdhs monthly shopping schedules from a pinned GitHub archive."""
import argparse
from collections import Counter
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
from zipfile import ZipFile

COMMIT = "ba437d6a6bfca875c38680e984eb50fd9284b7ce"
CHANNELS = {
    "CJ_live": ("CJ온스타일", "CJ온스타일"), "CJ_data": ("CJ온스타일", "CJ온스타일 플러스"),
    "GS_live": ("GS SHOP", "GS SHOP"), "GS_data": ("GS SHOP", "GS MY SHOP"),
    "HD_live": ("현대홈쇼핑", "현대홈쇼핑"), "HD_data": ("현대홈쇼핑", "현대홈쇼핑 플러스샵"),
    "LT_live": ("롯데홈쇼핑", "롯데홈쇼핑"), "LT_data": ("롯데홈쇼핑", "롯데원티비"),
    "NS_live": ("NS홈쇼핑", "NS홈쇼핑"), "NS_plus": ("NS홈쇼핑", "NS샵플러스"),
}
KST = timezone(timedelta(hours=9))

def clock(day, value):
    if not re.fullmatch(r"\d{2}:\d{2}",value or ""):
        return None
    h,m = map(int, value.split(":"))
    if m >= 60 or h > 24 or h == 24 and m != 0:
        return None
    return datetime.fromisoformat(day).replace(tzinfo=KST) + timedelta(hours=h, minutes=m)

def records(archive):
    for path in archive.namelist():
        m = re.fullmatch(r"[^/]+/(homeshopping/([^/]+)/(2026-\d\d)\.json)",path)
        if not m or m[2] not in CHANNELS or not "2026-06" <= m[3] <= "2026-10":
            continue
        company, channel = CHANNELS[m[2]]
        document = json.loads(archive.read(path))
        assert document["month"] == m[3]
        url = f"https://raw.githubusercontent.com/hdmzp/hdhs/{COMMIT}/{m[1]}"
        for day, offers in sorted(document["days"].items()):
            assert day.startswith(m[3])
            for index, offer in enumerate(offers):
                name = (offer.get("product") or "").strip()
                start = clock(day, offer.get("start"))
                if not name or not start or not "2025-09-01" <= start.date().isoformat() <= "2026-10-31":
                    continue
                row = dict(company=company, date=start.date().isoformat(), title=f"{channel} {day} 편성표",
                           source_url=url, source_day=day, source_row=index, source_type="third_party_schedule",
                           native_channel=channel, product_name=name, broadcast_start=start.isoformat(), time_precision="minute")
                end = clock(day, offer.get("end"))
                if end and end < start:
                    end += timedelta(days=1)
                if end and start < end <= start+timedelta(hours=24):
                    row["broadcast_end"] = end.isoformat()
                if isinstance(offer.get("price"), int) and offer["price"]>0:
                    row["listed_price_krw"] = offer["price"]
                if offer.get("link","").startswith("https://"):
                    row["product_url"] = offer["link"]
                if offer.get("pgm"):
                    row["program_name"] = offer["pgm"]
                yield row

SALES_CHANNELS = {
    "CJ온스타일": "CJ_live", "CJ온스타일 플러스": "CJ_data", "GS홈쇼핑": "GS_live",
    "GS홈쇼핑 마이샵": "GS_data", "현대홈쇼핑": "HD_live", "현대홈쇼핑 플러스샵": "HD_data",
    "롯데홈쇼핑": "LT_live", "롯데원티비": "LT_data", "NS홈쇼핑": "NS_live", "NS홈쇼핑 샵플러스": "NS_plus",
}

def sales_records(archive):
    for month in ["202606", "202607", "202608", "202609", "202610"]:
        path = "lavangba/data/" + month + ".json"
        member = next(n for n in archive.namelist() if n.endswith("/"+path))
        document = json.loads(archive.read(member))
        url = f"https://raw.githubusercontent.com/hdmzp/hdhs/{COMMIT}/{path}"
        for day, offers in sorted(document.items()):
            for index, offer in enumerate(offers):
                key = SALES_CHANNELS.get(offer["channel"])
                value = offer["sales_amt"]
                if key is None or type(value) is not int:
                    continue
                assert day == offer["date"] and day.startswith(month)
                company, channel = CHANNELS[key]
                date = datetime.strptime(day,"%Y%m%d").date().isoformat()
                yield dict(company=company, native_channel=channel, source_native_channel=offer["channel"],
                           date=date, broadcast_start=clock(date,offer["broadcast_start"]).isoformat(),
                           source_broadcast_end_hhmm=offer["broadcast_end"], source_item_start_hhmm=offer["item_start"],
                           source_item_end_hhmm=offer["item_end"], program_name=offer["pgm_title"], item_name=offer["item_name"],
                           source_segment_type=offer["type"], metric="estimated_broadcast_gross_transaction_value",
                           currency="KRW", source_sales_amt=value, estimated_gross_transaction_value_krw=value if value > 0 else None,
                           quality="positive_estimate" if value > 0 else ("source_zero_unconfirmed" if value == 0 else "source_negative_unconfirmed"), source_url=url,
                           upstream_report_url=offer["link"], source_day=day, source_row=index,
                           source_type="archived_third_party_estimate")

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path,help=f"GitHub codeload ZIP of hdmzp/hdhs commit {COMMIT}")
    parser.add_argument("output",type=Path)
    parser.add_argument("--sales", action="store_true", help="Write source-labelled historical transaction estimates instead of schedules.")
    args=parser.parse_args()
    temp=args.output.with_suffix(".part")
    counts=Counter()
    with ZipFile(args.archive) as archive:
        if archive.comment.decode()!=COMMIT:
            raise ValueError("Unexpected archive revision")
        with temp.open("w",encoding="utf8") as f:
            for row in (sales_records(archive) if args.sales else records(archive)):
                counts[row["company"]]+=1
                f.write(json.dumps(row,ensure_ascii=False)+"\n")
    temp.replace(args.output)
    print(counts)

if __name__=="__main__":
    main()

