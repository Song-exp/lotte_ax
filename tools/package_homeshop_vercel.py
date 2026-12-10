"""Stage the public UI and the same-origin API function for a Vercel deployment."""

from argparse import ArgumentParser
import json
from pathlib import Path
from shutil import copyfile
import sqlite3

from package_homeshop_runtime import DB, DEPLOY, ROOT, STATIC, STATIC_FILES, paired_lookup


FRONTEND_FILES = ("api/gateway.mjs", "api/session.mjs", "lib/session.mjs", "lib/question-scope.mjs", "middleware.js",
                  "package.json", "vercel.json", ".vercelignore")


def stage(destination):
    destination.mkdir(parents=True, exist_ok=True)
    expected = {*FRONTEND_FILES, "lib/plan-catalog.mjs", "public/employee-menu.js", "public/plan-lookup-data.js",
                *("public/" + name for name in STATIC_FILES)}
    for path in destination.rglob("*"):
        relative = path.relative_to(destination)
        if relative.parts[0] == ".vercel" or relative.as_posix() in {".gitignore", ".env.local"}:
            continue
        if path.is_symlink() or (path.is_file() and relative.as_posix() not in expected):
            raise ValueError(f"Use a dedicated Vercel output directory: {relative}")
    public = destination / "public"
    public.mkdir(exist_ok=True)
    for name in STATIC_FILES:
        copyfile(ROOT / STATIC / name, public / name)
    (public / "plan-lookup-data.js").write_bytes(paired_lookup(ROOT / DB))
    index = public / "index.html"
    html = index.read_text(encoding="utf-8")
    if html.count("</head>") != 1 or html.count("</header>") != 1:
        raise ValueError("Dashboard shell is missing its header or head")
    menu = ('<form class="employee-account" method="post" action="/api/session" hidden>'
            '<span></span><input type="hidden" name="action" value="logout">'
            '<button type="submit">로그아웃</button></form>')
    index.write_text(html.replace("</head>", '<script defer src="/employee-menu.js"></script></head>')
                         .replace("</header>", menu + "</header>"), encoding="utf-8")
    copyfile(ROOT / DEPLOY / "vercel/employee-menu.js", public / "employee-menu.js")
    for name in FRONTEND_FILES:
        (destination / name).parent.mkdir(parents=True, exist_ok=True)
        copyfile(ROOT / DEPLOY / "vercel" / name, destination / name)
    db = sqlite3.connect((ROOT / DB).as_uri() + "?mode=ro", uri=True)
    try:
        rows = db.execute("SELECT broadcast_id, product, category_name, sku FROM historical_plan ORDER BY broadcast_id").fetchall()
    finally:
        db.close()
    terms = {term.lower() for _, product, category, sku in rows
             for term in [category, sku, *product.split()] if not term.isdigit()}
    catalog = {"ids": [r[0] for r in rows], "terms": sorted(terms)}
    (destination / "lib/plan-catalog.mjs").write_text(
        "export const planCatalog = " + json.dumps(catalog, ensure_ascii=False) + ";\n", encoding="utf-8")
    return destination


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    print(stage(parser.parse_args().destination))
