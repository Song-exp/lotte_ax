"""Read dated public Hmall ranking pages; extract only programmes bearing the requested date."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
import html
import json
from pathlib import Path
import re
import time
from urllib.request import urlopen

def text_value(card, pattern):
    m = re.search(pattern, card, re.S)
    return html.unescape(re.sub("<[^>]+>", "", m[1])).strip() if m else ""

def read_day(day):
    url = "https://mylink.kr/hmallranking/daily/" + day.isoformat()
    for attempt in range(3):
        try:
            with urlopen(url,timeout=14) as r:
                doc = r.read().decode("utf8")
            break
        except OSError:
            if attempt == 2:
                return day.isoformat(), [], "download_failed"
            time.sleep(attempt+1)
    title = text_value(doc,r"<title>(.*?)</title>")
    if f"{day.year}년 {day.month}월 {day.day}일" not in title:
        return day.isoformat(), [], "date_mismatch"
    rows = []
    cards = re.findall(r"<article class='oi_box'>(.*?)</article>",doc,re.S)
    for card in cards:
        clock = text_value(card,r"<time datetime='([^']+)'")
        product = text_value(card,r"<h2 class='oi_title'>(.*?)</h2>")
        channel = text_value(card,r"<span class='oi_channel[^']*'>(.*?)</span>")
        if not re.fullmatch(day.isoformat()+r"T\d\d:\d\d",clock) or not product:
            continue
        if channel == "TV쇼핑": native="현대홈쇼핑"
        elif channel in {"플러스샵","플러스숍","플러스샵쇼핑"}: native="현대홈쇼핑 플러스샵"
        else: continue
        row = dict(company="현대홈쇼핑", date=day.isoformat(), native_channel=native, source_channel=channel,
                   title=title, source_url=url,source_type="third_party_daily_ranking",product_name=product,
                   broadcast_start=clock+":00+09:00",time_precision="minute")
        rank = text_value(card,r"<div class='oi_rank_bg'>(.*?)</div>")
        price = text_value(card,r"<div class='oi_price'>(.*?)</div>")
        idx = text_value(card,r"<span class='oi_index_value'>(.*?)</span>")
        if rank.isdigit(): row["source_rank"]=int(rank)
        if re.fullmatch(r"[\d,]+원",price): row["listed_price_krw"]=int(price[:-1].replace(",",""))
        if re.fullmatch(r"\d+(?:\.\d+)?",idx): row["source_purchase_index_display"]=float(idx)
        rows.append(row)
    return day.isoformat(), rows, "ok" if rows else ("no_matching_rows" if cards else "no_cards")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    opts=p.parse_args()
    first, last = date(2025,9,1), date(2026,6,20)
    output = opts.directory/"hmall_rank_schedule.jsonl"
    log, counts = {}, Counter()
    pending=output.with_suffix(".part")
    with ThreadPoolExecutor(max_workers=4) as pool, pending.open("w",encoding="utf8") as f:
        for day,rows,status in pool.map(read_day,(first+timedelta(days=i) for i in range((last-first).days+1))):
            log[day]=dict(status=status, rows=len(rows))
            counts[status]+=1
            for row in rows:
                f.write(json.dumps(row,ensure_ascii=False)+"\n")
    pending.replace(output)
    (opts.directory/"hmall_rank_fetch_log.json").write_text(json.dumps(log,indent=1),encoding="utf8")
    print(counts,sum(x["rows"] for x in log.values()))
if __name__=="__main__":
    main()

