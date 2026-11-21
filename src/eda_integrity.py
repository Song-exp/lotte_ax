"""Read-only checks for dataset contracts. Reports contain aggregate results."""

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import polars as pl
from openpyxl import load_workbook


def scan(path, spec):
    if path.suffix.lower() == ".parquet":
        frame = pl.scan_parquet(path)
        return frame, frame.collect_schema().names(), None
    if path.suffix.lower() == ".xlsx":
        expand = spec.get("expand_merged_cells", False)
        workbook = load_workbook(path, read_only=not expand, data_only=True)
        try:
            sheet = workbook[spec["sheet"]] if "sheet" in spec else workbook.active
            rows = iter(sheet.values)
            header = list(next(rows))
            if any(not isinstance(name, str) or not name for name in header) or len(set(header)) != len(header):
                return pl.LazyFrame(), header, None
            merged = {}
            if expand:
                for region in sheet.merged_cells.ranges:
                    anchor = sheet.cell(region.min_row, region.min_col).value
                    merged.update(dict.fromkeys(region.cells, anchor))
            values = (
                tuple(str(value) if value is not None else None for value in
                      (merged.get((i, j), value) for j, value in enumerate(row, 1)))
                for i, row in enumerate(rows, 2)
            )
            return pl.DataFrame(values, schema={name: pl.String for name in header}, orient="row").lazy(), header, None
        finally:
            workbook.close()
    if path.suffix.lower() not in {".csv", ".tsv"}:
        raise ValueError("지원하지 않는 파일 형식")
    separator = spec.get("separator", "\t" if path.suffix.lower() == ".tsv" else ",")
    with path.open("rb") as file:
        bom = file.read(3) == b"\xef\xbb\xbf"
    with path.open(encoding="utf-8-sig", newline="") as file:
        header = next(csv.reader(file, delimiter=separator, strict=True))
    return pl.scan_csv(path, separator=separator, infer_schema=False), header, bom


def clean(column):
    value = pl.col(column).cast(pl.String).str.strip_chars()
    return pl.when(value != "").then(value)


def normalize(column, rule):
    value = clean(column)
    if "width" in rule:
        # Only pad numeric identifiers. Textual codes and sentinels keep their meaning.
        value = pl.when(value.str.contains(r"^\d+$")).then(value.str.zfill(rule["width"])).otherwise(value)
    if rule.get("numeric_id"):
        value = value.cast(pl.Int64, strict=False).cast(pl.String)
    if rule.get("format"):
        value = parse_date(column, rule)
    return value


def parse_date(column, rule):
    value = clean(column)
    if rule.get("precision") == "datetime":
        return value.str.to_datetime(rule["format"], strict=False, time_unit="us")
    fmt = rule.get("format", "%Y-%m-%d")
    if fmt == "%Y%m":
        return (value + "01").str.to_date("%Y%m%d", strict=False)
    if rule.get("datetime"):
        value = value.str.slice(0, 10)
    return value.str.to_date(fmt, strict=False)


def parse_number(column, rule):
    value = clean(column)
    if rule.get("grouped"):
        # Leave malformed grouping for the cast to flag.
        value = pl.when(value.str.contains(r"^[+-]?\d{1,3}(,\d{3})+(\.\d+)?$")).then(value.str.replace_all(",", "")).otherwise(value)
    parsed = value.cast(pl.Float64, strict=False)
    return pl.when(parsed.is_finite()).then(parsed)


def summarize(frame, expressions):
    return frame.select(expressions).collect(engine="streaming").row(0, named=True)


def check(name, affected, *, issues=0, denominator=None, expected=None, observed=None,
          failure="확인 필요", note=None):
    return dict(check=name, status=failure if issues else "통과", exceptions=issues,
                denominator=denominator, rate=issues / denominator if denominator else None,
                expected=expected, observed=observed, affected_eda=affected, note=note)


def inspect_file(frame, header, bom, spec):
    affected = spec["affected_eda"]
    required = set(spec.get("required", []))
    required.update(spec.get("dates", {}) | spec.get("numbers", {}) | spec.get("distinct", {}))
    for key in spec.get("keys", []):
        required.update(key["columns"])
    for rule in spec.get("intervals", []):
        required.update([rule["start"], rule["end"]])
    missing = sorted(required - set(header))
    invalid_headers = len(header) - len(set(header)) + sum(not isinstance(name, str) or not name for name in header)
    extra = sorted(set(header) - set(spec["expected_header"]), key=str) if "expected_header" in spec else []
    if "expected_header" in spec:
        missing = sorted(set(missing) | (set(spec["expected_header"]) - set(header)))
    results = [check("헤더", affected, issues=len(missing) + len(extra) + invalid_headers,
                     expected=spec.get("expected_columns"), observed=dict(columns=len(header), missing=missing, extra=extra, invalid=invalid_headers),
                     failure="분석 보류" if missing or invalid_headers else "확인 필요")]
    if missing or invalid_headers:
        return results, False
    if "expected_columns" in spec:
        results.append(check("컬럼 수", affected, issues=int(len(header) != spec["expected_columns"]),
                             expected=spec["expected_columns"], observed=len(header)))
    if "bom" in spec:
        results.append(check("UTF-8 BOM", affected, issues=int(bom != spec["bom"]), expected=spec["bom"], observed=bom))
    metrics = [pl.len().alias("rows")]
    field_checks = {}
    for section, parser in [("dates", parse_date), ("numbers", parse_number)]:
        for column, rule in spec.get(section, {}).items():
            value, parsed = clean(column), parser(column, rule)
            exceptional = value.is_in(rule.get("sentinels", [])).fill_null(False)
            fields = {"blank": value.is_null(), "invalid": value.is_not_null() & parsed.is_null() & ~exceptional}
            if section == "dates":
                fields.update(first=parsed.filter(~exceptional).min(), last=parsed.filter(~exceptional).max(),
                              distinct=parsed.filter(~exceptional & parsed.is_not_null()).n_unique(), sentinel=exceptional)
            else:
                fields.update(zero=parsed == 0, negative=parsed < 0, total=parsed.sum())
            for name, expression in fields.items():
                count = name not in {"first", "last", "distinct", "total"}
                metrics.append((expression.sum() if count else expression).alias(f"{column}:{name}"))
            field_checks[column] = (fields.keys(), rule)
    for column, rule in spec.get("distinct", {}).items():
        value = normalize(column, rule)
        metrics.append(value.drop_nulls().n_unique().alias(f"{column}:unique"))
    for i, rule in enumerate(spec.get("intervals", [])):
        start = parse_date(rule["start"], spec["dates"][rule["start"]])
        end = parse_date(rule["end"], spec["dates"][rule["end"]])
        metrics.append((start > end).sum().alias(f"interval:{i}"))
    stats = summarize(frame, metrics)
    rows = stats["rows"]
    results.append(check("행 수", affected, issues=int(rows != spec.get("expected_rows", rows)),
                         expected=spec.get("expected_rows"), observed=rows, note="추출본이 바뀌면 기준을 다시 설정합니다."))
    for column, (names, rule) in field_checks.items():
        found = {name: stats[f"{column}:{name}"] for name in names}
        expected = dict(required=rule.get("required", False), **rule.get("expected", {}))
        broken = found["invalid"] + (found["blank"] if expected["required"] else 0)
        differs = any(str(found.get(name)) != str(value) for name, value in rule.get("expected", {}).items())
        results.append(check(f"형식 · {column}", affected, issues=broken, denominator=rows,
                             expected=expected, observed=found, failure=rule.get("failure", "분석 보류")))
        if differs:
            results.append(check(f"기준값 · {column}", affected, issues=1, expected=rule["expected"], observed=found))
        for name in ("negative", "zero", "sentinel", "blank"):
            if found.get(name) and name in rule.get("exceptions", {}):
                results.append(check(f"값 해석 · {column} · {name}", affected, issues=found[name], denominator=rows,
                                     failure=rule["exceptions"][name]))
    for column, rule in spec.get("distinct", {}).items():
        found = stats[f"{column}:unique"]
        results.append(check(f"고유 건수 · {column}", affected, issues=int(found != rule.get("expected", found)),
                             expected=rule.get("expected"), observed=found))
    for i, rule in enumerate(spec.get("intervals", [])):
        results.append(check(f"기간 역전 · {rule['start']} → {rule['end']}", affected, issues=stats[f"interval:{i}"],
                             denominator=rows, expected=0, failure=rule.get("failure", "확인 필요")))
    for key in spec.get("keys", []):
        columns = key["columns"]
        valid = pl.all_horizontal(normalize(c, spec.get("ids", {}).get(c, {})).is_not_null() for c in columns)
        payload = key.get("values", [c for c in header if c not in columns])
        if payload:
            payload_valid = pl.struct(payload).n_unique().alias("variants")
        else:
            payload_valid = pl.lit(1).alias("variants")
        groups = frame.filter(valid).group_by([normalize(c, spec.get("ids", {}).get(c, {})).alias(c) for c in columns]).agg(
            pl.len().alias("n"), payload_valid)
        grouped = summarize(groups, [pl.len().alias("unique"), pl.col("n").sum().alias("valid_rows"),
                                     (pl.col("n") > 1).sum().alias("duplicate_groups"),
                                     (pl.col("variants") > 1).sum().alias("conflict_groups"),
                                     (pl.col("n") - pl.col("variants")).sum().alias("exact_repeat_rows")])
        grouped["blank_rows"] = rows - grouped["valid_rows"]
        issues = grouped["blank_rows"] + grouped["duplicate_groups"]
        results.append(check(f"후보 키 · {' + '.join(columns)}", affected, issues=issues,
                             observed=grouped, failure=key.get("failure", "확인 필요"),
                             note="예외 건수는 키 공란 행과 중복 키 그룹의 합입니다. 충돌은 지정된 비교 컬럼 기준입니다."))
    return results, True


def inspect_join(rule, sources, specs):
    left_name, right_name = rule["left"], rule["right"]
    left, right = sources[left_name], sources[right_name]
    left_spec, right_spec = specs[left_name], specs[right_name]
    keys = [f"key_{i}" for i in range(len(rule["left_on"]))]
    mode = rule.get("kind", "lookup")
    if mode not in {"lookup", "latest", "interval"}:
        raise ValueError(f"지원하지 않는 조인 방식: {mode}")
    if not keys or len(keys) != len(rule["right_on"]):
        raise ValueError("조인 키의 길이가 일치해야 합니다.")
    left_cols = [normalize(c, left_spec.get("ids", {}).get(c, {})).alias(k) for c, k in zip(rule["left_on"], keys)]
    right_cols = [normalize(c, right_spec.get("ids", {}).get(c, {})).alias(k) for c, k in zip(rule["right_on"], keys)]
    if mode != "lookup":
        left_date = rule["left_date"]
        right_date = rule["right_start"]
        left_cols.append(parse_date(left_date, left_spec["dates"][left_date]).alias("fact_date"))
        right_cols.append(parse_date(right_date, right_spec["dates"][right_date]).alias("start"))
    if mode == "interval":
        column = rule["right_end"]
        endings = right_spec["dates"][column]
        value = parse_date(column, endings)
        right_cols.append(pl.when(clean(column).is_in(endings.get("open_end", []))).then(pl.date(9999, 12, 31)).otherwise(value).alias("end"))
    measures = rule.get("measures", {})
    left_cols.extend(parse_number(column, left_spec["numbers"][column]).fill_null(0).alias(name) for name, column in measures.items())
    by = keys + (["fact_date"] if mode != "lookup" else [])
    left = left.select(left_cols).group_by(by).agg(pl.len().cast(pl.Int64).alias("source_rows"),
                                                  *[pl.col(c).sum() for c in measures]).collect(engine="streaming")
    right = right.select(right_cols).drop_nulls()
    if mode == "lookup":
        if rule.get("presence_only"):
            right = right.join(left.select(keys).drop_nulls().lazy(), on=keys, how="semi").unique(keys).with_columns(matches=pl.lit(1))
        else:
            right = right.group_by(keys).len(name="matches")
        right = right.collect(engine="streaming")
        matches = left.join(right, on=keys, how="left")
    elif mode == "latest":
        right = right.group_by([*keys, "start"]).len(name="matches").collect(engine="streaming")
        valid = left.drop_nulls(by)
        joined = valid.sort("fact_date").join_asof(right.sort("start"), left_on="fact_date", right_on="start", by=keys,
                                                  check_sortedness=False, allow_exact_matches=rule.get("allow_exact_matches", True))
        matches = left.join(joined.select(*by, "matches"), on=by, how="left")
    else:
        right = right.filter(pl.col("start") <= pl.col("end")).collect(engine="streaming")
        counts = (left.select(by).drop_nulls().lazy().join(right.lazy(), on=keys)
                  .filter(pl.col("fact_date").is_between(pl.col("start"), pl.col("end")))
                  .group_by(by).len(name="matches").collect(engine="streaming"))
        matches = left.join(counts, on=by, how="left")
    count = pl.col("matches").fill_null(0).cast(pl.Int64)
    source_rows = pl.col("source_rows")
    multiple = count.clip(lower_bound=1)
    stats = matches.select(source_rows.sum().alias("left_rows"),
                           *[source_rows.filter(condition).sum().alias(label) for label, condition in
                             [("zero", count == 0), ("one", count == 1), ("multiple", count > 1)]],
                           (source_rows * multiple).sum().alias("after_left_join_rows"),
                           *[expression for name in measures for expression in
                             [pl.col(name).sum().alias(f"{name}_before"), (pl.col(name) * multiple).sum().alias(f"{name}_after"),
                              pl.col(name).filter(count == 0).sum().alias(f"{name}_unmatched"),
                              (pl.col(name) * (multiple - 1)).sum().alias(f"{name}_delta")]]).row(0, named=True)
    decisions = []
    for name, field, expected_status in [
        ("복수 매칭과 행 증식", "multiple", rule.get("multiple", "분석 보류")),
        ("미매칭", "zero", rule.get("unmatched", "확인 필요")),
    ]:
        decisions.append(check(name, rule["affected_eda"], issues=stats[field], denominator=stats["left_rows"],
                               expected=0, failure=expected_status))
    conditions = {field: rule[field] for field in ("left_date", "right_start", "right_end", "allow_exact_matches", "presence_only")
                  if field in rule}
    return {"name": rule["name"], "kind": mode, "left": left_name, "right": right_name,
            "left_on": rule["left_on"], "right_on": rule["right_on"], "conditions": conditions,
            "results": decisions, "counts": stats}


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def csv_width_check(path, spec, expected):
    separator = spec.get("separator", "\t" if path.suffix.lower() == ".tsv" else ",")
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = csv.reader(file, delimiter=separator, strict=True)
        next(rows)
        total = invalid = 0
        for row in rows:
            total += 1
            invalid += len(row) != expected
    return check("CSV 레코드 컬럼 수", spec["affected_eda"], issues=invalid, denominator=total,
                 expected=expected, observed={"records": total}, failure="분석 보류")


def run(contract, data_root, hash_files):
    sources = {}
    report = {"dataset": contract["dataset"], "extract": contract.get("extract"),
              "run_at": datetime.now(timezone.utc).isoformat(), "files": [], "joins": []}
    for name, spec in contract["files"].items():
        paths = list(data_root.glob(spec["path"]))
        entry = {"name": name, "grain": spec["grain"], "path_pattern": spec["path"]}
        report["files"].append(entry)
        if len(paths) != 1:
            entry["results"] = [check("입력 파일 선택", spec["affected_eda"], issues=1, expected=1,
                                      observed=len(paths), failure="분석 보류")]
            continue
        path = paths[0]
        entry.update(file=path.name, bytes=path.stat().st_size, sha256=digest(path) if hash_files else None)
        try:
            frame, header, bom = scan(path, spec)
            if path.suffix.lower() in {".csv", ".tsv"}:
                width = csv_width_check(path, spec, len(header))
                if width["exceptions"]:
                    entry["results"] = [width]
                    continue
            entry["results"], valid = inspect_file(frame, header, bom, spec)
            if path.suffix.lower() in {".csv", ".tsv"}:
                entry["results"].insert(0, width)
            if valid:
                sources[name] = frame
        except (OSError, ValueError, TypeError, KeyError, StopIteration, csv.Error, pl.exceptions.PolarsError) as error:
            entry["results"] = [check("읽기 또는 검사 실패", spec["affected_eda"], issues=1,
                                      observed=type(error).__name__, failure="분석 보류")]
    for rule in contract.get("joins", []):
        try:
            result = inspect_join(rule, sources, contract["files"])
        except (ValueError, KeyError, pl.exceptions.PolarsError) as error:
            result = {"name": rule["name"], "results": [check("조인 검사 미완료", rule["affected_eda"], issues=1,
                      observed=type(error).__name__, failure="분석 보류")]}
        report["joins"].append(result)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--skip-hash", action="store_true", help="빠른 재실행에서는 SHA-256 계산 생략")
    args = parser.parse_args()
    contract = json.loads(args.contract.read_text(encoding="utf-8"))
    report = run(contract, args.data_root, not args.skip_hash)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, default=str, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    print(args.output)
    return int(any(c["status"] == "분석 보류" for entry in [*report["files"], *report["joins"]] for c in entry["results"]))


if __name__ == "__main__":
    raise SystemExit(main())
