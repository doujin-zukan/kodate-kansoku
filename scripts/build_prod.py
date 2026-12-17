#!/usr/bin/env python3
"""戸建て価格診断サイト 本番生成器（kodate.kurousagi-investor.com 用）。

診断モデルは試作（build_proto.py）の分解方式をそのまま踏襲する:
  適正価格 = 土地値 + 建物残存価値

データの扱い（2026-12-10 本番化方針）:
  - 母集団・件数・価格推移・築年補正係数・建物残存価値は、不動産情報
    ライブラリAPI（XPT001）で取得した最新データ（data/raw_api/）から
    最新12四半期（直近3年ローリング）で再集計する。
  - API は最寄駅までの距離（徒歩分数）を返さないため、徒歩帯アンカー
    （土地値カーブ・総額方式カーブ）は、徒歩分数を含む公表データ
    （data/raw/、2022Q1–2024Q3）から求めた帯ごとの「形状」を、
    最新期間の駅別中央値（土地のみ／土地と建物それぞれ）で水準補正して使う。
  - 建物残存価値は、最新期間の「土地と建物」取引について
    （総額 − 駅別の土地単価中央値×土地面積）÷ 延床面積 で測る
    （試作は徒歩帯カーブで土地値を引いたが、徒歩分数が無いため
     駅別の土地単価中央値で代用する。構造×築年数の減衰が試作と
     大きく乖離しないことは検証済み）。

入力: data/raw_api/tx_api_en.csv（scripts/fetch_api.py の出力）
      data/raw/*.csv（徒歩帯カーブの形状用、試作と同じ公表データ）
出力: data/out_prod/t11〜t16、site/index.html、site/area-tsukuba.html、
      site/robots.txt、site/sitemap.xml、site/assets/icon/*
"""
import json
import pathlib
import re
import shutil

import numpy as np
import pandas as pd

import build_proto as bp

ROOT = pathlib.Path(__file__).resolve().parent.parent
RAW_API = ROOT / "data" / "raw_api"
OUT = ROOT / "data" / "out_prod"
SITE = ROOT / "site"
OUT.mkdir(parents=True, exist_ok=True)
SITE.mkdir(parents=True, exist_ok=True)

BASE_URL = "https://kodate.kurousagi-investor.com"
TYPE_LB, TYPE_LO, CLS_TXN = bp.TYPE_LB, bp.TYPE_LO, bp.CLS_TXN
AGE_ORDER = bp.AGE_ORDER
LAND_LOT_MIN, LAND_LOT_MAX = bp.LAND_LOT_MIN, bp.LAND_LOT_MAX


def load_df(rawdir, files, mapping_file="tx_station_mapping.json", line_label="TX"):
    """build_proto.load_all と同じ整形を、任意の raw ディレクトリに対して行う。"""
    mapping = json.loads((ROOT / "scripts" / mapping_file)
                         .read_text(encoding="utf-8"))
    name2id, stations = {}, []
    for st in sorted(mapping["stations"], key=lambda z: z["order"]):
        stations.append({"id": st["id"], "name_ja": st["name_ja"],
                         "line": st.get("line", line_label)})
        for nm in st["name_data"]:
            name2id[nm] = st["id"]
    usecols = ["Type", "Price information classification",
               "City,Town,Ward,Village", "District",
               "Nearest station : Name", "Nearest station : Distance",
               "Total transaction value", "Area(㎡)",
               "Building : Total floor area", "Building : Construction year",
               "Building : Structure", "Transaction timing"]
    frames = []
    for fn in files:
        d = pd.read_csv(rawdir / fn, dtype=str, low_memory=False,
                        usecols=lambda c: c in usecols or c.startswith("Area("))
        # ヘッダの ㎡ 表記ゆれを吸収する
        d = d.rename(columns={c: "Area(㎡)" for c in d.columns
                              if c.startswith("Area(")})
        frames.append(d[usecols])
        print(f"loaded {fn}: {len(d)} rows")
    df = pd.concat(frames, ignore_index=True)
    df = df.rename(columns={"Area(㎡)": "LandArea"})
    df[["year", "quarter"]] = df["Transaction timing"].apply(
        lambda s: pd.Series(bp.parse_period(s)))
    df["station_id"] = df["Nearest station : Name"].map(name2id)
    df = df[df["station_id"].notna()
            & (df["Price information classification"] == CLS_TXN)].copy()
    df["land_area"] = bp.to_num(df["LandArea"])
    df["floor_area"] = bp.to_num(df["Building : Total floor area"])
    df["price"] = bp.to_num(df["Total transaction value"])
    df["build_year"] = bp.to_num(df["Building : Construction year"])
    df["age"] = df["year"] - df["build_year"]
    df["age_band"] = df["age"].apply(bp.age_band)
    df["tsubo"] = df["price"] / df["land_area"] * 3.305785
    df["m2_bldg"] = df["price"] / df["floor_area"]
    wp = df["Nearest station : Distance"].apply(bp.walk_parse)
    df["band_key"] = [w[0] for w in wp]
    df["rep_min"] = [w[1] for w in wp]
    df["struct"] = df["Building : Structure"].apply(bp.struct_group)
    df["pidx"] = df["year"] * 4 + df["quarter"]
    return df, stations


def scale_anchors(anchors, scale):
    out = []
    for a in anchors:
        b = dict(a)
        for f in ("q1", "median", "q3"):
            b[f] = round(a[f] * scale, 1) if a[f] is not None else None
        out.append(b)
    return out


def resolve_residuals(d):
    """resid_m2 を持つ DataFrame から構造×築年数の解決テーブルを作る
    （build_proto.compute_residuals の解決ロジックと同一）。"""
    raw = {}
    for sg, _lab in bp.STRUCT_GROUPS:
        for band in AGE_ORDER:
            sub = d[(d["struct"] == sg) & (d["age_band"] == band)]["resid_m2"].dropna()
            raw[(sg, band)] = {"n": int(len(sub)),
                               "median": round(float(sub.median()), 1) if len(sub) else None}
    allage = {}
    for band in AGE_ORDER:
        sub = d[d["age_band"] == band]["resid_m2"].dropna()
        allage[band] = {"n": int(len(sub)),
                        "median": round(float(sub.median()), 1) if len(sub) else None}
    resolved = {}
    for sg, _lab in bp.STRUCT_GROUPS:
        for bi, band in enumerate(AGE_ORDER):
            cell = raw[(sg, band)]
            if cell["n"] >= bp.MIN_RESID_N and cell["median"] is not None:
                resolved[(sg, band)] = {**cell, "value": max(0.0, cell["median"]),
                                        "source": "実測"}
                continue
            found = None
            for width in range(1, len(AGE_ORDER)):
                lo_i, hi_i = max(0, bi - width), min(len(AGE_ORDER) - 1, bi + width)
                bands = AGE_ORDER[lo_i:hi_i + 1]
                sub = d[(d["struct"] == sg) & (d["age_band"].isin(bands))]["resid_m2"].dropna()
                if len(sub) >= bp.MIN_RESID_N:
                    found = {"n": int(len(sub)), "median": round(float(sub.median()), 1),
                             "value": max(0.0, round(float(sub.median()), 1)),
                             "source": f"築年帯統合（{'・'.join(bands)}）"}
                    break
            if found is None and allage[band]["n"] >= bp.MIN_RESID_N:
                found = {**allage[band], "value": max(0.0, allage[band]["median"]),
                         "source": "全構造の同築年帯"}
            if found is None:
                sub = d["resid_m2"].dropna()
                found = {"n": int(len(sub)), "median": round(float(sub.median()), 1),
                         "value": max(0.0, round(float(sub.median()), 1)),
                         "source": "全構造・全築年"}
            resolved[(sg, band)] = found
    return raw, resolved, allage


def compute_prod(new, old, stations):
    latest = int(new["pidx"].max())
    d3 = new[new["pidx"] > latest - 12]           # 最新12四半期
    o3 = old[old["year"] >= bp.YEAR_FROM]          # 形状用（2022Q1–2024Q3）
    lb, lo = d3[d3["Type"] == TYPE_LB], d3[d3["Type"] == TYPE_LO]
    lo_lot = lo[(lo["land_area"] >= LAND_LOT_MIN) & (lo["land_area"] <= LAND_LOT_MAX)]
    o_lb, o_lo = o3[o3["Type"] == TYPE_LB], o3[o3["Type"] == TYPE_LO]
    o_lo_lot = o_lo[(o_lo["land_area"] >= LAND_LOT_MIN)
                    & (o_lo["land_area"] <= LAND_LOT_MAX)]

    def med_tsubo(d):
        t = d["tsubo"].dropna()
        return float(t.median()) if len(t) else np.nan

    pool_land_scale = med_tsubo(lo_lot) / med_tsubo(o_lo_lot)
    pool_lb_scale = med_tsubo(lb) / med_tsubo(o_lb)
    pool_land_anchors_old = bp.build_anchors(o_lo_lot)
    pool_lb_anchors_old = bp.build_anchors(o_lb)
    pool_land_anchors = scale_anchors(pool_land_anchors_old, pool_land_scale)
    pool_lb_anchors = scale_anchors(pool_lb_anchors_old, pool_lb_scale)
    pool_age = bp.age_table(lb)
    pool_land_unit = med_tsubo(lo_lot)  # 円/坪（残存価値の土地値用）

    st_stats = {}
    for st in stations:
        sid = st["id"]
        s_lb, s_lo = lb[lb["station_id"] == sid], lo_lot[lo_lot["station_id"] == sid]
        s_o_lb = o_lb[o_lb["station_id"] == sid]
        s_o_lo = o_lo_lot[o_lo_lot["station_id"] == sid]
        # 土地カーブ
        old_land = bp.build_anchors(s_o_lo)
        old_land_n = int(s_o_lo["tsubo"].count())
        land_mode = "station" if (len(old_land) >= 2
                                  and old_land_n >= bp.STATION_LAND_MIN_N
                                  and int(s_lo["tsubo"].count()) >= 10) else "pooled"
        if land_mode == "station":
            sc = med_tsubo(s_lo) / med_tsubo(s_o_lo) \
                if int(s_lo["tsubo"].count()) >= 10 and int(s_o_lo["tsubo"].count()) >= 10 \
                else pool_land_scale
            land_anchors = scale_anchors(old_land, sc)
        else:
            land_anchors = pool_land_anchors
        # 総額方式カーブ
        old_lb_a = bp.build_anchors(s_o_lb)
        lb_mode = "station" if (len(old_lb_a) >= 2
                                and int(s_o_lb["tsubo"].count()) >= bp.STATION_LB_MIN_N
                                and int(s_lb["tsubo"].count()) >= 20) else "pooled"
        if lb_mode == "station":
            sc = med_tsubo(s_lb) / med_tsubo(s_o_lb) \
                if int(s_lb["tsubo"].count()) >= 20 and int(s_o_lb["tsubo"].count()) >= 20 \
                else pool_lb_scale
            lb_anchors = scale_anchors(old_lb_a, sc)
        else:
            lb_anchors = pool_lb_anchors
        # 残存価値用の駅別土地単価（最新・土地のみ80–400㎡の中央値）
        unit = med_tsubo(s_lo) if int(s_lo["tsubo"].count()) >= 20 else pool_land_unit
        st_stats[sid] = {
            "id": sid, "name_ja": st["name_ja"], "line": st.get("line", "TX"),
            "lb_n": int(len(s_lb)), "lb_n_tsubo": int(s_lb["tsubo"].count()),
            "lo_n": int(len(lo[lo["station_id"] == sid])),
            "lo_lot_n": int(len(s_lo)), "lo_lot_n_tsubo": int(s_lo["tsubo"].count()),
            "land_anchors": land_anchors, "land_mode": land_mode,
            "lb_anchors": lb_anchors, "lb_mode": lb_mode,
            "overall": bp.overall_stats(s_lb),
            "age": bp.resolve_age_from_pooled(bp.age_table(s_lb), pool_age),
            "land_unit": unit,
        }

    # 建物残存価値（最新データ、駅別土地単価で土地値を引く）
    d = lb.dropna(subset=["land_area", "floor_area", "price"]).copy()
    d = d[(d["floor_area"] > 0) & (d["land_area"] > 0)]
    unit_map = {sid: s["land_unit"] for sid, s in st_stats.items()}
    d["land_val"] = d.apply(
        lambda r: unit_map[r["station_id"]] * (r["land_area"] / 3.305785), axis=1)
    d["resid_m2"] = (d["price"] - d["land_val"]) / d["floor_area"] / 10000
    raw_resid, resolved_resid, _allage = resolve_residuals(d)
    resid = {sg: {band: resolved_resid[(sg, band)] for band in AGE_ORDER}
             for sg, _lab in bp.STRUCT_GROUPS}

    # 推移（2020Q1〜最新、LB）
    dt = new[(new["year"] >= bp.TREND_FROM) & (new["Type"] == TYPE_LB)]
    ly, lq = (latest - 1) // 4, (latest - 1) % 4 + 1
    periods, y, q = [], bp.TREND_FROM, 1
    while (y, q) <= (ly, lq):
        periods.append(f"{y}Q{q}")
        q += 1
        if q == 5:
            y, q = y + 1, 1
    trend = {}
    for st in stations:
        sub = dt[dt["station_id"] == st["id"]]
        g = sub.groupby(["year", "quarter"])["tsubo"]
        med, cnt = g.median(), g.count()
        arr = []
        for p in periods:
            yy, qq = int(p[:4]), int(p[-1])
            n = int(cnt.get((yy, qq), 0))
            m = med.get((yy, qq))
            arr.append({"m": round(float(m) / 10000, 1) if n >= 3 and pd.notna(m) else None,
                        "n": n})
        trend[st["id"]] = arr

    pooled = {"land_anchors": pool_land_anchors, "lb_anchors": pool_lb_anchors,
              "age": pool_age, "overall": bp.overall_stats(lb),
              "lb_n": int(len(lb)), "lo_lot_n": int(lo_lot["tsubo"].count())}
    first = latest - 11  # 診断窓の先頭四半期の pidx
    diag = {"latest": (ly, lq),
            "start": ((first - 1) // 4, (first - 1) % 4 + 1)}
    return st_stats, pooled, resid, raw_resid, trend, periods, diag


def write_csvs(st_stats, pooled, resid, raw_resid, trend, periods, stations, suffix="", pool_label="TX全駅プール"):
    rows = []
    for st in stations:
        s = st_stats[st["id"]]
        rows.append({"station_id": s["id"], "station_ja": s["name_ja"],
                     "lb_n": s["lb_n"], "lb_n_tsubo": s["lb_n_tsubo"],
                     "lo_n_all": s["lo_n"], "lo_n_lot80_400": s["lo_lot_n"],
                     "lo_lot_n_tsubo": s["lo_lot_n_tsubo"],
                     "land_mode": s["land_mode"], "lb_mode": s["lb_mode"]})
    rows.append({"station_id": "POOLED", "station_ja": pool_label,
                 "lb_n": pooled["lb_n"], "lb_n_tsubo": pooled["overall"]["n_tsubo"],
                 "lo_n_all": "", "lo_n_lot80_400": "",
                 "lo_lot_n_tsubo": pooled["lo_lot_n"], "land_mode": "", "lb_mode": ""})
    pd.DataFrame(rows).to_csv(OUT / f"t11_station_populations{suffix}.csv", index=False)

    def anchor_rows(getter):
        out = []
        for st in stations:
            s = st_stats[st["id"]]
            for a in getter(s):
                out.append({"station_id": s["id"], "station_ja": s["name_ja"], **a})
        for a in getter(None):
            out.append({"station_id": "POOLED", "station_ja": pool_label, **a})
        return out
    pd.DataFrame(anchor_rows(lambda s: s["land_anchors"] if s else pooled["land_anchors"])) \
        .to_csv(OUT / f"t12_land_anchors_by_station{suffix}.csv", index=False)
    pd.DataFrame(anchor_rows(lambda s: s["lb_anchors"] if s else pooled["lb_anchors"])) \
        .to_csv(OUT / f"t13_lb_total_anchors_by_station{suffix}.csv", index=False)

    rows = []
    for sg, lab in bp.STRUCT_GROUPS:
        for band in AGE_ORDER:
            r, z = raw_resid[(sg, band)], resid[sg][band]
            rows.append({"struct": sg, "struct_ja": lab, "age_band": band,
                         "raw_n": r["n"], "raw_median_man_m2": r["median"],
                         "resolved_value_man_m2": z["value"],
                         "resolved_n": z["n"], "source": z["source"]})
    pd.DataFrame(rows).to_csv(OUT / f"t14_residual_by_structure_age{suffix}.csv", index=False)

    rows = []
    for st in stations:
        s = st_stats[st["id"]]
        for band in AGE_ORDER:
            rows.append({"station_id": s["id"], "station_ja": s["name_ja"],
                         "age_band": band, **s["age"][band]})
    for band in AGE_ORDER:
        rows.append({"station_id": "POOLED", "station_ja": pool_label,
                     "age_band": band, **pooled["age"][band], "source": "pooled"})
    pd.DataFrame(rows).to_csv(OUT / f"t15_age_coefficients_by_station{suffix}.csv", index=False)

    rows = []
    for st in stations:
        for p, cell in zip(periods, trend[st["id"]]):
            rows.append({"station_id": st["id"], "station_ja": st["name_ja"],
                         "period": p, "n_tsubo": cell["n"], "tsubo_median": cell["m"]})
    pd.DataFrame(rows).to_csv(OUT / f"t16_trend_by_station{suffix}.csv", index=False)


FOOTER_PROD = """
<footer>
  <p>データ出典：国土交通省「不動産情報ライブラリ」のAPI機能（不動産価格（取引価格・成約価格）情報）で取得した取引価格情報をもとに集計・加工して作成。対象期間：診断の基準データは__DIAG_PERIOD__（直近3年・最新12四半期）、価格推移は__TREND_PERIOD__。価格情報区分は「取引価格情報」です。土地値の算定には「宅地（土地のみ）」取引のうち土地面積80〜400㎡のものを、建物残存価値の算定には「宅地（土地と建物）」取引を用いています。土地価格の徒歩分数による変化（徒歩帯カーブの形状）は、徒歩分数を含む公表データ（2022年第1四半期〜2024年第3四半期）の集計から求め、その水準を診断の基準データに合わせて補正しています。建物残存価値の算出では、土地値を駅別の土地単価中央値で見積もっています。</p>
  <p>__CREDIT__</p>
</footer>
"""


ADSENSE_LOADER = (
    '<link rel="preconnect" href="https://pagead2.googlesyndication.com" crossorigin>\n'
    '<script async src="https://pagead2.googlesyndication.com/pagead/js/'
    'adsbygoogle.js?client=ca-pub-9549524315892885" '
    'crossorigin="anonymous"></script>\n'
)
def ad_slot(pos):
    # 手動広告（2026-12-17 社長指示で1ページ4枠程度へ増枠）
    return (
        f'<!-- observatory-{pos} -->\n'
        '<div class="ad-slot" style="margin:16px 0;text-align:center">\n'
        '<ins class="adsbygoogle" style="display:block" '
        'data-ad-client="ca-pub-9549524315892885" data-ad-slot="9533069498" '
        'data-ad-format="auto" data-full-width-responsive="true"></ins>\n'
        '<script>(adsbygoogle = window.adsbygoogle || []).push({});</script>\n'
        '</div>\n'
    )


ADSENSE_SLOT = ad_slot("top")


def add_extra_ads(html):
    """本文中盤2枠(mid1/mid2)＋フッター直前1枠(bottom)を追加する。

    中盤はscript外のセクション/表/リスト/カードの閉じタグ直後に入れる
    （script内文字列に当てない）。
    """
    script_ranges = [(m.start(), m.end()) for m in
                     re.finditer(r"<script[\s>].*?</script>", html, re.S)]
    def in_script(i):
        return any(a <= i < b for a, b in script_ranges)
    def eff(pos):
        # script（巨大なデータJSON等）を除いた表示上の位置
        return pos - sum(min(b, pos) - a for a, b in script_ranges if a < pos)
    total = eff(len(html))
    bounds = []
    for m in re.finditer(r"</(?:section|table|ul|details)>|<h2[\s>]|<details[\s>]", html):
        pos = m.end() if m.group(0).startswith("</") else m.start()
        if not in_script(m.start()) and total * 0.15 < eff(pos) < total * 0.9:
            bounds.append(pos)
    spots = []
    if total >= 4000 and bounds:
        for frac in (0.42, 0.68):
            spots.append(min(bounds, key=lambda b: abs(eff(b) - total * frac)))
        spots = sorted(set(spots), reverse=True)
    for i, s in enumerate(spots):
        pos = "mid2" if len(spots) == 2 and i == 0 else "mid1"
        html = html[:s] + "\n" + ad_slot(pos) + html[s:]
    if len(spots) < 2 and "</footer>" in html:
        # 中盤が取れない短いページ（診断トップ等）はフッター末尾にも1枠
        html = html.replace("</footer>", ad_slot("footer") + "</footer>", 1)
    if "<footer>" in html:
        html = html.replace("<footer>", ad_slot("bottom") + "<footer>", 1)
    elif "</body>" in html:
        html = html.replace("</body>", ad_slot("bottom") + "</body>", 1)
    return html


def prod_template(tpl, title, desc, canon_path):
    t = tpl.replace('<meta name="robots" content="noindex, nofollow">',
                    f'<meta name="description" content="{desc}">\n'
                    f'<link rel="canonical" href="{BASE_URL}{canon_path}">')
    t = t.replace('<div class="proto">試作（プロトタイプ）・非公開ページです</div>\n', "")
    # AdSense: ローダーは </head> 直前、手動スロットはナビ直後（追従広告は入れない）
    assert "</head>" in t and "</nav>" in t
    t = t.replace("</head>", ADSENSE_LOADER + "</head>", 1)
    # 記事カテゴリ（2026-12-14 社長指示：価格・エリアに続く新カテゴリ）
    t = t.replace("</nav>", '  <a href="articles/">記事</a>\n</nav>', 1)
    t = t.replace("</nav>", "</nav>\n" + ADSENSE_SLOT, 1)
    return t



def station_page(st, s, footer, diag_ja):
    """駅別ページ（総武線追加に伴い全駅分を生成）。"""
    anchors = "".join(
        f'<tr><td class="l">{a["label"]}</td><td>{a["rep"]}</td><td>{a["n_tsubo"]}</td>'
        f'<td>{bp.fmt(a["q1"])}</td><td><strong>{bp.fmt(a["median"])}</strong></td>'
        f'<td>{bp.fmt(a["q3"])}</td></tr>' for a in s["land_anchors"])
    pool_note = ("" if s["land_mode"] == "station" else
                 f'<p class="note">この駅の土地取引サンプルが薄いため、土地値カーブは{s["line"]}全駅プールのものを表示しています。</p>')
    med = bp.fmt(s["overall"]["median"])
    return add_extra_ads(f"""<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="description" content="{s["line"]} {s["name_ja"]}駅の戸建て相場。国土交通省の実取引価格（{diag_ja}）から土地値カーブと取引件数を表示します。">
<link rel="canonical" href="{BASE_URL}/station/{st["id"]}.html">
<link rel="icon" type="image/png" sizes="512x512" href="../assets/icon/favicon.png">
<link rel="manifest" href="../manifest.webmanifest">
<meta name="theme-color" content="#0e7c86">
<title>{s["name_ja"]}駅の戸建て相場｜{s["line"]} 戸建て価格診断</title>
{ADSENSE_LOADER}<style>{bp.CSS}</style>
</head>
<body>
<header class="site"><div class="wrap">
  <img class="icon" src="../assets/icon/icon-512.png" alt="サイトアイコン" width="64" height="64">
  <div><h1>{s["name_ja"]}駅の戸建て相場</h1>
  <p>{s["line"]}｜土地値＋建物残存価値で診断します</p></div>
</div></header>
<div class="wrap">
<nav class="tabs">
  <a href="../index.html?station={st["id"]}">価格診断</a>
  <a href="../area-tsukuba.html">エリア相場（駅別）</a>
  <a href="../articles/">記事</a>
</nav>
{ADSENSE_SLOT}
<div class="tiles" style="margin-top:10px">
  <div class="tile"><div class="v">{s["lb_n"]}件</div><div class="k">土地と建物の取引（直近3年）</div></div>
  <div class="tile"><div class="v">{s["lo_lot_n_tsubo"]}件</div><div class="k">土地のみ取引 80〜400㎡（直近3年）</div></div>
  <div class="tile"><div class="v">{med}万円/坪</div><div class="k">土地と建物の坪単価 中央値</div></div>
</div>
<h2>土地値カーブ（徒歩帯アンカー）</h2>
<div class="card">
<p style="margin-top:0">「宅地（土地のみ）」取引（土地面積80〜400㎡）の徒歩帯ごとの坪単価です。診断の基準データは直近3年（{diag_ja}）です。徒歩帯ごとの形状は徒歩分数を含む公表データ（2022〜2024年）の集計から求め、水準は基準データに合わせて補正しています。</p>
{pool_note}
<div style="overflow-x:auto"><table>
<tr><th class="l">徒歩帯（アンカー）</th><th>代表点（分）</th><th>件数</th><th>坪単価 Q1</th><th>坪単価 中央値</th><th>坪単価 Q3</th></tr>
{anchors}
</table></div>
<p class="note"><a href="../index.html?station={st["id"]}">{s["name_ja"]}駅で戸建て価格を診断する</a></p>
</div>
{footer}
</div>
</body>
</html>
""")


def two_step_js(line_id, station_id, on_change):
    """路線→駅の2段階選択JS。?station= 指定時はその駅の路線を自動選択する。"""
    return f"""
function populateStations(keepId) {{
  const line = document.getElementById("{line_id}").value;
  const sel = document.getElementById("{station_id}");
  sel.innerHTML = "";
  Object.keys(DATA.stations).forEach(function (id) {{
    const st = DATA.stations[id];
    if (st.line !== line) return;
    const o = document.createElement("option");
    o.value = id; o.textContent = st.name_ja;
    sel.appendChild(o);
  }});
  if (keepId && DATA.stations[keepId] && DATA.stations[keepId].line === line) sel.value = keepId;
  else if (line === "TX" && DATA.stations["tsukuba"]) sel.value = "tsukuba";
}}
document.getElementById("{line_id}").addEventListener("change", function () {{
  populateStations(null); {on_change}();
}});
(function () {{
  const q = new URLSearchParams(location.search).get("station");
  if (q && DATA.stations[q]) {{
    document.getElementById("{line_id}").value = DATA.stations[q].line;
    populateStations(q);
  }} else populateStations(null);
}})();
"""


ARTICLE_SLUG = "mansion-price-6months-down"
ARTICLE_TITLE = "都心マンション6カ月連続下落！13年半ぶり前年割れ、今買うと損する理由"
ARTICLE_DESC = "都心6区の中古マンション価格が6カ月連続下落し約13年半ぶりに前年割れ。成約件数減・在庫増・金利上昇・転売規制で下押し圧力は続くのか、戸建てへの波及と今買うべきか解説します。"


def article_shell(title, desc, canon_path, h1, lead, body, footer, og_image=None):
    og = ""
    if og_image:
        og = (f'<meta name="robots" content="max-image-preview:large">\n'
              f'<meta property="og:type" content="article">\n'
              f'<meta property="og:title" content="{h1}">\n'
              f'<meta property="og:description" content="{desc}">\n'
              f'<meta property="og:url" content="{BASE_URL}{canon_path}">\n'
              f'<meta property="og:image" content="{BASE_URL}{og_image}">\n'
              f'<meta property="og:image:width" content="1200">\n'
              f'<meta property="og:image:height" content="675">\n'
              f'<meta name="twitter:card" content="summary_large_image">\n'
              f'<meta name="twitter:image" content="{BASE_URL}{og_image}">\n')
    return add_extra_ads(f"""<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="description" content="{desc}">
{og}<link rel="canonical" href="{BASE_URL}{canon_path}">
<link rel="icon" type="image/png" sizes="512x512" href="../assets/icon/favicon.png">
<link rel="manifest" href="../manifest.webmanifest">
<meta name="theme-color" content="#0e7c86">
<title>{title}</title>
{ADSENSE_LOADER}<style>{bp.CSS}</style>
</head>
<body>
<header class="site"><div class="wrap">
  <img class="icon" src="../assets/icon/icon-512.png" alt="サイトアイコン" width="64" height="64">
  <div><h1>{h1}</h1><p>{lead}</p></div>
</div></header>
<div class="wrap">
<nav class="tabs">
  <a href="../index.html">価格診断</a>
  <a href="../area-tsukuba.html">エリア相場（駅別）</a>
  <a href="./"><strong>記事</strong></a>
</nav>
{ADSENSE_SLOT}
{body}
{footer}
</div>
</body>
</html>
""")


def articles_index(footer):
    body = f"""
<div class="card">
<p style="margin-top:0">不動産価格の動きと、戸建てを買う・売る判断に役立つ記事をまとめています。数字は出典を明記し、事実と見通しを分けて書きます。</p>
<p style="margin:0 0 10px"><a href="{ARTICLE_SLUG}.html"><img src="{ARTICLE_SLUG}.jpg" alt="{ARTICLE_TITLE}" width="1200" height="675" loading="lazy" style="width:100%;height:auto;border-radius:8px"></a></p>
<h2><a href="{ARTICLE_SLUG}.html">{ARTICLE_TITLE}</a></h2>
<p>{ARTICLE_DESC}</p>
<p class="note">2026年12月14日公開</p>
</div>
<p class="note"><a href="../index.html">戸建て価格診断で、気になる物件の適正価格を調べる</a></p>
"""
    return article_shell(
        "記事｜戸建て価格診断", "不動産価格の下落・金利・相場の見通しなど、戸建て購入判断に役立つ記事一覧です。",
        "/articles/", "記事", "不動産価格の動きを、数字で読む", body, footer)


def article_page(footer):
    body = """
<p style="margin:14px 0"><img src="mansion-price-6months-down.jpg" alt="都心マンション6カ月連続下落！13年半ぶり前年割れ、今買うと損する理由" width="1200" height="675" fetchpriority="high" style="width:100%;height:auto;border-radius:8px"></p>
<div class="card">
<p style="margin-top:0"><strong>ついに来ました。</strong>上がり続けるのが当たり前だった都心マンションが、<strong>6カ月連続で下落</strong>し、約13年半ぶりに前年の水準を割り込みました。「不動産は下がらない」「今買わないと一生買えない」と煽られて高値づかみした人は、ここからが本当の地獄かもしれません。</p>
<p>しかも下がっているのは価格だけではありません。売れる件数は減り、売れ残りの在庫は積み上がり、金利は上がり、転売への規制まで強まっています。材料が全部、同じ方向を向いています。この記事では、確認できた数字をもとに「まだ下がるのか」「戸建てにも波及するのか」「今買うと損なのか」を整理します。</p>
</div>

<h2>何が起きたのか：都心6区が6カ月連続下落、13年半ぶり前年割れ</h2>
<div class="card">
<p style="margin-top:0">東京カンテイが2026年11月24日に発表した2026年10月の中古マンション価格（70㎡換算、希望売り出し価格）によると、千代田・中央・港・新宿・文京・渋谷の<strong>都心6区は1億7,520万円で前月比1.5％下落、6カ月連続のマイナス</strong>でした。前年同月比でも1.1％下回り、2013年3月以来、約13年半ぶりの前年割れです。</p>
<p>東京23区全体でも1億2,421万円、前月比1.6％下落で5カ月連続のマイナス。都心だけの話ではなく、下落は23区全体へ広がっています。東京カンテイは、価格動向の先行指標となる値下げ率も拡大しており、下落局面入りの兆しが出始めていると分析しています。</p>
<p class="note">注意：この「6カ月連続下落」は、都心6区の中古マンションの希望売り出し価格の話です。不動産全体や戸建てが一律に6カ月下がった、という意味ではありません。ここを取り違えると判断を誤ります。</p>
</div>

<h2>本当に怖いのは価格より「売れていない」こと</h2>
<div class="card">
<p style="margin-top:0">東日本不動産流通機構によると、2026年10月の首都圏の中古マンション成約価格は4,979万円で前年同月比6.5％下落。成約件数は同19.7％減で7カ月連続の減少、在庫件数は同22.5％増で8カ月連続の増加となり、5万3,510件に達しました。</p>
<p><strong>売り物は増えているのに、買い手は減っている。</strong>これが一番まずい組み合わせです。売り主が「今のうちに売りたい」と増えるほど、買い手は「もっと下がるかも」と待ちます。待つ人が増えるほど売れず、売れないほど値下げが進む。下落局面の典型的な悪循環に入りかけています。</p>
<p>新築も無傷ではありません。不動産経済研究所によると、2026年10月の首都圏の新築マンション平均価格は9,308万円で前年同月比5.9％下落し、3カ月連続で前年を下回りました。東京23区では1億2,937万円で同15.5％下落、都心6区では前年同月の2億2,626万円から1億8,394万円へ約19％も下がっています。</p>
</div>

<h2>なぜ下がるのか：買える人がいなくなった</h2>
<div class="card">
<p style="margin-top:0">最大の理由はシンプルで、<strong>価格が実需層の購買力を超えた</strong>ことです。都心6区で70㎡換算1億7,520万円。夫婦で世帯年収2,000万円でも、簡単には手が届きません。値上がり期待で買っていた投資・転売目的の買い手が引けば、残るのは「住むために買う人」だけ。その人たちが買えない価格では、相場は維持できません。</p>
<p>そこに金利上昇が追い打ちをかけています。住宅ローン金利が上がれば、同じ返済額で借りられる金額は減ります。借りられる金額が減れば、買える価格も下がる。価格を支えていた「安い金利で大きく借りられる」という前提が崩れつつあります。</p>
<p>さらに、転売・投機への規制も強まっています。引き渡し前の転売禁止や購入戸数の制限、短期転売への課税強化の議論など、「買ってすぐ売って儲ける」買い手は減る方向です。値上がり益を狙う人が減り、利益確定の売りが増えれば、下押し圧力はさらに強まります。</p>
</div>


<h2>一番の問題は「実需がない」こと</h2>
<div class="card">
<p style="margin-top:0">不動産価格を最後に支えるのは、投資家でも転売屋でもありません。<strong>実際に住むために買う人＝実需</strong>です。その実需が、今の価格では買えていません。</p>
<p>都心6区の中古マンションは70㎡換算で1億7,520万円。世帯年収2,000万円の夫婦でも簡単には届かない水準です。報道では、東京23区のファミリー向け中古物件で平均の販売希望価格が1億2,018万円なのに対し、購入希望者が実際に問い合わせた物件の平均価格は7,481万円だったという数字も出ています。売り手の希望と、買い手が実際に動ける価格の間に、約4,500万円もの開きがある計算です。</p>
<p>値上がり期待がある間は、投資・転売目的の買い手がその開きを埋めていました。しかし金利が上がり、転売規制が強まり、「買えば上がる」が崩れた今、その買い手は引いています。残った実需は今の価格では買えない。<strong>買える人がいない価格は、維持できません。</strong>これが下落の核心です。</p>
</div>

<h2>数字が全部、同じ方向を向いている</h2>
<div class="card">
<p style="margin-top:0">東日本レインズの2026年10月度データ（首都圏・中古マンション）を見ると、悪化は価格だけではありません。</p>
<div style="overflow-x:auto"><table>
<tr><th class="l">指標</th><th>2026年10月</th><th>前年同月比</th></tr>
<tr><td class="l">成約価格</td><td>4,979万円</td><td>-6.5％（6カ月連続下落）</td></tr>
<tr><td class="l">成約㎡単価</td><td>79.44万円/㎡</td><td>-6.9％（6カ月連続下落）</td></tr>
<tr><td class="l">成約件数</td><td>3,392件</td><td>-19.7％（7カ月連続減少）</td></tr>
<tr><td class="l">新規登録件数（売り出し）</td><td>20,072件</td><td>+25.8％（5カ月連続増加）</td></tr>
<tr><td class="l">在庫件数</td><td>53,510件</td><td>+22.5％（8カ月連続増加）</td></tr>
</table></div>
<p><strong>売り出しは増え、成約は減り、在庫は積み上がる。</strong>在庫53,510件を成約3,392件で割ると約15.8カ月分。単純計算で、1年以上売れ残る量の物件が市場に滞留しています。売り主同士が買い手を奪い合う状態になれば、値下げ競争が始まるのは自然な流れです。</p>
<p class="note">成約件数については、東日本レインズが2025年1月以降のシステム改修の影響の可能性を注記しています。件数だけでなく、価格・在庫・新規登録の動きと合わせて見る必要があります。</p>
</div>

<h2>金利上昇が「買える価格」を直接下げている</h2>
<div class="card">
<p style="margin-top:0">日銀は2026年9月に政策金利を1.25％程度まで引き上げました。住宅ローンでは、三菱UFJ銀行と三井住友銀行が2026年12月から変動型の基準金利を0.25ポイント引き上げ、全期間固定のフラット35は2026年12月に3.85％と、現行制度で最も高い水準を更新しています。2024年初めのフラット35が1.87％だったことを考えると、約2倍です。</p>
<p>金利が上がると、同じ月々の返済額で借りられる金額は減ります。借りられる金額が減れば、実需が払える価格も下がります。つまり金利上昇は、気分の問題ではなく、<strong>買える価格の上限そのものを機械的に下げる</strong>要因です。日銀が追加利上げに含みを持たせる限り、この下押し圧力は続きます。</p>
</div>

<h2>人口減少という、逃げられない逆風</h2>
<div class="card">
<p style="margin-top:0">総務省が発表した2026年1月1日時点の日本人の人口は1億1,973万6,483人で、前年から約91万7千人（0.76％）減り、減少幅は過去最大でした。日本人の人口減少は17年連続です。総人口でも、2026年11月1日現在の概算値は1億2,243万人で、前年同月から53万人減っています。</p>
<p>家を買う人の母数そのものが、毎年数十万人単位で減っています。都心の一部エリアは人口流入で支えられても、日本全体では「買う人が増え続ける」前提はもう成り立ちません。実需が細る中で価格だけが上がり続ける相場は、どこかで調整が入ります。その調整が、都心マンションから始まった可能性があります。</p>
</div>

<h2>まだ下がるのか：1〜2割下がってからが本番という見方も</h2>
<div class="card">
<p style="margin-top:0">東京カンテイの高橋雅之上席主任研究員は、都心6区では投機による過熱感の揺り戻しが来ているとし、来年にかけて上昇基調に転じる状況は考えにくいと分析しています。さらに「価格が1〜2割下がり、中古の魅力である手頃感が戻った時に下げ止まるかが注目だ」と指摘しています。</p>
<p>つまり、<strong>今の下落は「終わり」ではなく「始まり」かもしれない</strong>ということです。前年割れはたった1.1％。ここから手頃感が戻る水準まで下がるとすれば、下落幅はまだ大きくなる可能性があります。もちろん、将来の価格が必ず下がると断定はできません。金利や政策、景気で流れは変わります。ただ、少なくとも「下がり始めた直後に慌てて買う」理由は見当たりません。</p>
</div>

<h2>戸建てはどうなる？都心マンションと一緒くたにするな</h2>
<div class="card">
<p style="margin-top:0">ここが一番大事です。都心マンションの下落が、そのまま郊外の戸建ての下落を意味するわけではありません。報道では、金利上昇による負担増を嫌い、価格を抑えた郊外や戸建てへ需要が流れているという見方も出ています。都心マンションが高すぎて買えない人が、郊外の戸建てに目を向けるなら、戸建て需要はむしろ支えられる可能性があります。</p>
<p>ただし戸建てにも変化の兆しはあります。東日本レインズの2026年10月度では、首都圏の中古戸建は価格の上昇が10カ月続いた一方、成約件数の減少と在庫件数の増加が2カ月連続となりました。価格はまだ下がっていなくても、売れ行きと在庫は悪化し始めている、という読み方ができます。</p>
<p>一方で、金利上昇は戸建て購入者にも効きます。借りられる金額が減れば、戸建ての価格にも下押し圧力がかかります。土地の値段は駅・エリアで大きく違うため、「不動産が下がるから全部下がる」と雑に考えるのは危険です。</p>
<p>だからこそ、物件ごとに「土地値＋建物残存価値」で適正価格を見る必要があります。相場全体の煽りに流されず、気になる物件が実取引水準と比べて高いのか安いのかを、数字で確認してください。</p>
<p><a href="../index.html"><strong>戸建て価格診断で、気になる物件の適正価格を調べる</strong></a></p>
<p><a href="../area-tsukuba.html">エリア相場（駅別）で、駅ごとの土地値・取引件数を見る</a></p>
</div>

<h2>結論：今は「急いで買う」局面ではない</h2>
<div class="card">
<p style="margin-top:0">都心マンションは6カ月連続下落で13年半ぶりの前年割れ。成約件数は減り、在庫は増え、金利と規制は下押し方向。材料を見る限り、価格がすぐに反転して上がり続けるシナリオは描きにくい状況です。</p>
<p>売る側は、値下がりが進む前に売り切る判断が重要になります。買う側は、慌てて高値づかみせず、値下げ物件と実取引水準を見比べて、適正価格以下で買える物件だけを狙う局面です。</p>
<p class="note">本記事は2026年12月14日時点で確認できた公表データと報道をもとにした見通しであり、将来の価格下落を保証するものではありません。購入・売却の判断は、個別物件の条件とご自身の資金計画をもとに行ってください。</p>
</div>

<h2>出典</h2>
<div class="card">
<ul style="margin-top:0">
<li><a href="https://diamond.jp/articles/-/405142?page=2" rel="noopener">ダイヤモンド・オンライン「マンション価格ダダ下がりなのに規制強化」</a>（東京カンテイ、東日本不動産流通機構、不動産経済研究所の数値を引用）</li>
<li><a href="https://news.yahoo.co.jp/articles/ff98e241e8243e223983536069f530d43679a653" rel="noopener">読売新聞オンライン（Yahoo!ニュース）「都心6区の中古マンション下落局面の兆し」</a></li>
<li><a href="https://finance.yahoo.co.jp/news/detail/dd0b936df463d0af69b6d289e27e08f293871e75" rel="noopener">プレジデントオンライン（Yahoo!ファイナンス）「マンション高騰に終わりが見えた」</a></li>
<li><a href="https://news.livedoor.com/article/detail/32798539/" rel="noopener">ライブドアニュース「首都圏中古マンション成約価格5000万円割れ」</a>（東日本レインズ2026年10月度の数値を引用）</li>
<li><a href="https://miraias.co.jp/column_detail.php?id=220" rel="noopener">住宅ローン金利の推移（2026年12月時点）</a>（日銀・三菱UFJ銀行・住宅金融支援機構の数値を引用）</li>
<li><a href="https://www.asahi.com/articles/ASV7Y2VZXV7YULFA01NM.html" rel="noopener">朝日新聞「日本人過去最大91万人減」</a>（総務省発表）</li>
</ul>
</div>
"""
    return article_shell(
        ARTICLE_TITLE + "｜戸建て価格診断", ARTICLE_DESC,
        f"/articles/{ARTICLE_SLUG}.html", ARTICLE_TITLE,
        "2026年12月14日公開｜記事", body, footer,
        og_image=f"/articles/{ARTICLE_SLUG}.jpg")


def main():
    # TX（既存）と総武線（2026-12-12 社長指示で追加）を路線ごとに集計し、
    # プール・残存価値は路線別に持つ（TX側の数値は従来と同一）。
    lines = [
        ("TX", "tx_api_en.csv", "tx_station_mapping.json", "", "TX全駅プール"),
        ("総武線", "sobu_api_en.csv", "sobu_station_mapping.json", "_sobu", "総武線全駅プール"),
        ("総武本線", "sobu_main_api_en.csv", "sobu_main_station_mapping.json", "_sobu_main", "総武本線全駅プール"),
        ("山手線", "yamanote_api_en.csv", "yamanote_station_mapping.json", "_yamanote", "山手線全駅プール"),
        ("常磐線", "joban_api_en.csv", "joban_station_mapping.json", "_joban", "常磐線全駅プール"),
        ("小田原線", "odawara_api_en.csv", "odawara_station_mapping.json", "_odawara", "小田原線全駅プール"),
        ("東西線", "tozai_api_en.csv", "tozai_station_mapping.json", "_tozai", "東西線全駅プール"),
    ]
    stations, st_stats, trend = [], {}, {}
    pooled_by_line, resid_by_line = {}, {}
    periods = diag = None
    for line_label, api_file, mapping_file, suffix, pool_label in lines:
        new, sts = load_df(RAW_API, [api_file], mapping_file, line_label)
        old, _ = load_df(bp.RAWDIR, bp.RAW_FILES, mapping_file, line_label)
        stats, pooled, resid, raw_resid, tr, periods, diag = compute_prod(new, old, sts)
        write_csvs(stats, pooled, resid, raw_resid, tr, periods, sts,
                   suffix=suffix, pool_label=pool_label)
        stations.extend(sts)
        st_stats.update(stats)
        trend.update(tr)
        pooled_by_line[line_label] = pooled
        resid_by_line[line_label] = resid
        print(f"[{line_label}] stations={len(sts)} LB合計={pooled['lb_n']} "
              f"土地のみ80-400={pooled['lo_lot_n']}")

    (sy, sq), (ey, eq) = diag["start"], diag["latest"]
    diag_ja = f"{sy}年第{sq}四半期〜{ey}年第{eq}四半期"
    trend_ja = f"{bp.TREND_FROM}年第1四半期〜{ey}年第{eq}四半期"

    icon_src, icon_dst = ROOT / "assets" / "icon", SITE / "assets" / "icon"
    icon_dst.mkdir(parents=True, exist_ok=True)
    for f in sorted(icon_src.iterdir()):
        if f.is_file():
            shutil.copy2(f, icon_dst / f.name)
    (SITE / "manifest.webmanifest").write_text(json.dumps({
        "name": "その戸建て価格は適正か？ 戸建て価格診断",
        "short_name": "戸建て価格診断",
        "start_url": "/", "scope": "/", "display": "standalone",
        "background_color": "#0e7c86", "theme_color": "#0e7c86",
        "icons": [
            {"src": "/assets/icon/icon-192.png", "sizes": "192x192", "type": "image/png", "purpose": "any"},
            {"src": "/assets/icon/icon-512.png", "sizes": "512x512", "type": "image/png", "purpose": "any"},
            {"src": "/assets/icon/icon-maskable-192.png", "sizes": "192x192", "type": "image/png", "purpose": "maskable"},
            {"src": "/assets/icon/icon-maskable-512.png", "sizes": "512x512", "type": "image/png", "purpose": "maskable"},
        ]}, ensure_ascii=False, indent=1), encoding="utf-8")

    payload = {
        "stations": {sid: {k: s[k] for k in
                           ("name_ja", "line", "lb_n", "lb_n_tsubo", "lo_lot_n_tsubo",
                            "land_mode", "lb_mode", "land_anchors", "lb_anchors",
                            "overall", "age")}
                     for sid, s in st_stats.items()},
        "pooled": pooled_by_line["TX"], "pooled_by_line": pooled_by_line,
        "resid": resid_by_line["TX"], "resid_by_line": resid_by_line}
    order = [st["id"] for st in stations]
    # 駅選択は2段階（2026-12-12社長指示）：最初に路線、次に駅。
    # 初期表示の駅optionはTX分のみとし、JSが路線選択に応じて差し替える。
    # これにより秋葉原をTX・総武線の両方に出せる。
    options = "\n".join(
        f'    <option value="{st["id"]}"{" selected" if st["id"] == "tsukuba" else ""}>{st["name_ja"]}</option>'
        for st in stations if st["line"] == "TX")
    line_options = ('    <option value="TX" selected>つくばエクスプレス（TX）</option>\n'
                    '    <option value="総武線">総武線</option>\n'
                    '    <option value="総武本線">総武本線</option>\n'
                    '    <option value="山手線">山手線</option>\n'
                    '    <option value="常磐線">常磐線</option>\n'
                    '    <option value="小田原線">小田急小田原線</option>\n'
                    '    <option value="東西線">東京メトロ東西線</option>')
    footer = (FOOTER_PROD.replace("__DIAG_PERIOD__", diag_ja)
              .replace("__TREND_PERIOD__", trend_ja)
              .replace("__CREDIT__", bp.CREDIT))
    data_json = json.dumps(payload, ensure_ascii=False)

    def fix_wording(t):
        # テンプレート内の TX 前提の文言を2路線対応に置換する
        reps = [
            ("TX（つくばエクスプレス）沿線｜土地値＋建物残存価値で診断します",
             "TX（つくばエクスプレス）・総武線・総武本線・山手線・常磐線・小田原線・東西線沿線｜土地値＋建物残存価値で診断します"),
            ("最寄り駅（TX）", "最寄り駅（TX・総武線・総武本線・山手線・常磐線・小田原線・東西線）"),
            ("建物の残存価値はTX沿線全体の取引から構造・築年数ごとに測った中央値で",
             "建物の残存価値は同じ路線の沿線全体の取引から構造・築年数ごとに測った中央値で"),
            ("駅のサンプルが薄い場合はTX全駅プールのカーブを使い",
             "駅のサンプルが薄い場合は同じ路線の全駅プールのカーブを使い"),
            ("建物残存価値はTX沿線全体の取引について",
             "建物残存価値は同じ路線の沿線全体の取引について"),
            ('t += " ※サンプルが薄いため、土地値カーブはTX全駅プールのものを使います。";',
             't += " ※サンプルが薄いため、土地値カーブは" + st.line + "全駅プールのものを使います。";'),
            ("const rc = DATA.resid[struct][band];",
             "const rc = DATA.resid_by_line[st.line][struct][band];"),
            ('"、土地値カーブはTX全駅プール（この駅の土地取引サンプル不足のため）"',
             '"、土地値カーブは" + st.line + "全駅プール（この駅の土地取引サンプル不足のため）"'),
            ('"、参考方式のカーブもTX全駅プールを使用"',
             '"、参考方式のカーブも" + st.line + "全駅プールを使用"'),
            ("<h1>TX沿線エリアの相場</h1>", "<h1>TX・総武線・総武本線・山手線・常磐線・小田原線・東西線沿線エリアの相場</h1>"),
            ("駅の土地取引が薄い場合はTX全駅プールのカーブを表示し",
             "駅の土地取引が薄い場合は同じ路線の全駅プールのカーブを表示し"),
            ("<h2>建物残存価値（TX全駅プール・構造×築年数）</h2>",
             "<h2>建物残存価値（路線別プール・構造×築年数）</h2>"),
            ("建物の価値は駅よりも構造と築年数で決まるため、TX沿線全体で測っています。",
             "建物の価値は駅よりも構造と築年数で決まるため、路線ごとに沿線全体で測っています。"),
            ('"この駅の土地取引サンプルが薄いため、土地値カーブはTX全駅プールのものを表示しています。"',
             '"この駅の土地取引サンプルが薄いため、土地値カーブは" + st.line + "全駅プールのものを表示しています。"'),

        ]
        for a, b in reps:
            t = t.replace(a, b)
        return t

    idx_tpl = prod_template(
        bp.INDEX_TEMPLATE,
        "その戸建て価格は適正か？｜TX・総武線・総武本線・山手線・常磐線・小田原線・東西線沿線 戸建て価格診断",
        "TX（つくばエクスプレス）・総武線・総武本線・山手線・常磐線・小田原線・東西線沿線の戸建て価格を、国土交通省の実取引価格から"
        "「土地値＋建物残存価値」で診断。駅・徒歩分数・構造・築年数から適正価格を推定します。",
        "/")
    idx_tpl = idx_tpl.replace("<title>その戸建て価格は適正か？｜TX沿線 価格診断（試作）</title>",
                              "<title>その戸建て価格は適正か？｜TX・総武線・総武本線・山手線・常磐線・小田原線・東西線沿線 戸建て価格診断</title>")
    idx_tpl = fix_wording(idx_tpl)
    idx_tpl = idx_tpl.replace(
        '<label for="station">最寄り駅（TX・総武線・総武本線・山手線・常磐線・小田原線・東西線）</label>\n'
        '  <select id="station">__STATION_OPTIONS__</select>',
        '<label for="line">路線</label>\n'
        '  <select id="line">__LINE_OPTIONS__</select>\n'
        '  <label for="station">最寄り駅</label>\n'
        '  <select id="station">__STATION_OPTIONS__</select>')
    idx_tpl = idx_tpl.replace(
        'document.getElementById("station").addEventListener("change", stationInfo);',
        'document.getElementById("station").addEventListener("change", stationInfo);'
        + two_step_js("line", "station", "stationInfo"))
    footer_top = footer.replace(
        "</footer>",
        '  <section style="margin:8px 0 4px;text-align:left">'
        '<h2 style="font-size:22px;font-weight:700;color:#1c1917;margin:0 0 10px">運営者のブログ</h2>'
        '<p style="margin:0 0 8px"><a href="https://kurousagi-investor.com/" style="font-size:20px;color:#1a73e8;text-decoration:none">黒うさぎの秘密のアトリエ</a></p>'
        '<p style="font-size:16px;color:#6b7280;line-height:1.6;margin:0">31歳で資産6,000万円を突破したとある投資家のブログ。海外旅行、トレカ投資、子育てなどセミリタイア生活のリアルを記録しています</p>'
        '</section>\n</footer>')
    index_html = (idx_tpl.replace("__CSS__", bp.CSS).replace("__FOOTER__", footer_top)
                  .replace("__LINE_OPTIONS__", line_options)
                  .replace("__STATION_OPTIONS__", options)
                  .replace("__DATA_JSON__", data_json)
                  .replace("__ORDER_JSON__", json.dumps(order)))
    (SITE / "index.html").write_text(add_extra_ads(index_html), encoding="utf-8")

    resid_rows = []
    for line_label, _f, _m, _sfx, _pl in lines:
        resid = resid_by_line[line_label]
        for sg, lab in bp.STRUCT_GROUPS:
            for band in AGE_ORDER:
                z = resid[sg][band]
                resid_rows.append(
                    f'<tr><td class="l">{line_label}・{lab}</td><td class="l">{band}</td>'
                    f'<td><strong>{bp.fmt(z["value"])}</strong></td><td>{z["n"]}</td>'
                    f'<td class="l">{z["source"]}</td></tr>')
    rank = sorted(stations, key=lambda st: -st_stats[st["id"]]["lb_n"])
    rank_rows = []
    for st in rank:
        s = st_stats[st["id"]]
        rank_rows.append(
            f'<tr><td class="l"><a href="station/{st["id"]}.html">{s["line"]} {s["name_ja"]}</a></td>'
            f'<td>{s["lb_n"]}</td><td>{s["lo_n"]}</td>'
            f'<td>{s["lo_lot_n_tsubo"]}</td>'
            f'<td class="l">{"この駅の土地取引" if s["land_mode"] == "station" else s["line"] + "全駅プール（駅サンプル不足）"}</td></tr>')
    trend_json = json.dumps({"periods": periods, "series": trend}, ensure_ascii=False)
    area_tpl = prod_template(
        bp.AREA_TEMPLATE, "TX・総武線・総武本線・山手線・常磐線・小田原線・東西線沿線エリアの相場",
        "TX（つくばエクスプレス）・総武線・総武本線・山手線・常磐線・小田原線・東西線沿線の駅別相場。国土交通省の実取引価格から、"
        "土地値カーブ・価格推移・建物残存価値・取引件数を駅ごとに表示します。",
        "/area-tsukuba.html")
    area_tpl = area_tpl.replace("<title>TX沿線エリアの相場｜駅別の土地値・推移（試作）</title>",
                                "<title>TX・総武線・総武本線・山手線・常磐線・小田原線・東西線沿線エリアの相場｜駅別の土地値・推移</title>")
    area_tpl = area_tpl.replace("2022年第1四半期〜2024年第3四半期", diag_ja)
    area_tpl = area_tpl.replace("2020年第1四半期〜2024年第3四半期", trend_ja)
    area_tpl = area_tpl.replace(
        "「宅地（土地のみ）」取引（土地面積80〜400㎡）の徒歩帯ごとの坪単価です。点がアンカー（実測の中央値）、線が帯のあいだの線形補間です。",
        "「宅地（土地のみ）」取引（土地面積80〜400㎡）の徒歩帯ごとの坪単価です。点がアンカー（中央値）、線が帯のあいだの線形補間です。徒歩帯ごとの形状は徒歩分数を含む公表データ（2022〜2024年）の集計から求め、水準は診断の基準データ（直近3年）に合わせて補正しています。")
    area_tpl = fix_wording(area_tpl)
    area_tpl = area_tpl.replace(
        '<label for="stationSel">駅を選択</label>\n'
        '<select id="stationSel">__STATION_OPTIONS__</select>',
        '<label for="lineSel">路線</label>\n'
        '<select id="lineSel">__LINE_OPTIONS__</select>\n'
        '<label for="stationSel">駅を選択</label>\n'
        '<select id="stationSel">__STATION_OPTIONS__</select>')
    area_tpl = area_tpl.replace(
        'document.getElementById("stationSel").addEventListener("change", render);',
        'document.getElementById("stationSel").addEventListener("change", render);'
        + two_step_js("lineSel", "stationSel", "render"))
    area_html = (area_tpl.replace("__CSS__", bp.CSS).replace("__FOOTER__", footer)
                 .replace("__LINE_OPTIONS__", line_options)
                 .replace("__STATION_OPTIONS__", options)
                 .replace("__RESID_ROWS__", "\n".join(resid_rows))
                 .replace("__RANK_ROWS__", "\n".join(rank_rows))
                 .replace("__DATA_JSON__", data_json)
                 .replace("__TREND_JSON__", trend_json))
    (SITE / "area-tsukuba.html").write_text(add_extra_ads(area_html), encoding="utf-8")

    # 駅別ページ（全駅）
    st_dir = SITE / "station"
    st_dir.mkdir(parents=True, exist_ok=True)
    for st in stations:
        (st_dir / f'{st["id"]}.html').write_text(
            station_page(st, st_stats[st["id"]], footer, diag_ja), encoding="utf-8")

    art_dir = SITE / "articles"
    art_dir.mkdir(parents=True, exist_ok=True)
    (art_dir / "index.html").write_text(articles_index(footer), encoding="utf-8")
    (art_dir / f"{ARTICLE_SLUG}.html").write_text(article_page(footer), encoding="utf-8")

    (SITE / "robots.txt").write_text(
        "User-agent: *\nAllow: /\n"
        f"Sitemap: {BASE_URL}/sitemap.xml\n", encoding="utf-8")
    (SITE / "ads.txt").write_text(
        "google.com, pub-9549524315892885, DIRECT, f08c47fec0942fa0\n",
        encoding="utf-8")
    (SITE / "404.html").write_text(
        "<!DOCTYPE html>\n<html lang=\"ja\">\n<head>\n<meta charset=\"utf-8\">\n"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
        "<title>ページが見つかりません｜戸建て価格診断</title>\n</head>\n<body>\n"
        "<h1>ページが見つかりません</h1>\n"
        "<p>お探しのページは見つかりませんでした。"
        "<a href=\"/\">トップへ戻る</a></p>\n</body>\n</html>\n",
        encoding="utf-8")
    (SITE / ".htaccess").write_text(
        "RewriteEngine Off\n"
        "ErrorDocument 404 /404.html\n", encoding="utf-8")
    urls = [f"{BASE_URL}/", f"{BASE_URL}/area-tsukuba.html",
            f"{BASE_URL}/articles/", f"{BASE_URL}/articles/{ARTICLE_SLUG}.html"] + \
        [f'{BASE_URL}/station/{st["id"]}.html' for st in stations]
    (SITE / "sitemap.xml").write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
        + "".join(f"<url><loc>{u}</loc></url>\n" for u in urls)
        + "</urlset>\n", encoding="utf-8")

    print(f"wrote site/index.html ({len(index_html)} chars), "
          f"area-tsukuba.html ({len(area_html)} chars), station pages={len(stations)}")
    print(f"診断窓: {diag_ja} / 推移: {trend_ja}")
    for line_label, _f, _m, _sfx, _pl in lines:
        print(f"=== {line_label} 駅別母集団（LB, 最新12四半期）===")
        for st in stations:
            if st["line"] != line_label:
                continue
            s = st_stats[st["id"]]
            print(f'{s["name_ja"]}: LB={s["lb_n"]} LO(80-400)={s["lo_lot_n_tsubo"]} '
                  f'land={s["land_mode"]} lb={s["lb_mode"]} '
                  f'坪単価中央値={s["overall"]["median"]}')
        resid = resid_by_line[line_label]
        print(f"=== {line_label} 建物残存価値（万円/㎡）木造・軽量鉄骨 ===")
        for sg in ("W", "LS"):
            print(sg, {b: resid[sg][b]["value"] for b in AGE_ORDER})


if __name__ == "__main__":
    main()
