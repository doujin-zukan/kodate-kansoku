#!/usr/bin/env python3
"""戸建て価格診断サイト サイトアイコンの生成スクリプト。

モチーフ: AI生成の矢澤にこ（ラブライブ！）が一万円札の札束を持つ
イラスト。背景はティール無地。

来歴（社長決定 2026-12-08）:
  - 社長発案「ラブライブのにこにーが札束持ってる画像にするか」で着手。
    当初案 A（ウインク＋八重歯、顔横に札束）/ B（両手に扇状の札）を
    作成したが、社長がアニメ本編のスクショ（薄暗い場面で見上げる
    企み顔のにこ）を提示し「もうちょいネタっぽさ感じさせて欲しい」と指示。
  - スクショの空気感で作り直した C 案（暗い背景・キラキラした目で
    見上げる企み笑い＋帯付き札束）と D 案（ティール背景・星の目＋
    両手に扇状の札）を提示し、社長が C 案を選択。
  - さらに社長指示「背景はDね」を受け、C のキャラ・表情・札束は
    そのままに背景だけ D のティールへ差し替えた合成版を最終原画として
    確定した（2026-12-08 社長決定）。
  - 却下・不採用の候補（オリジナルキャラ案 a/b/c、にこ案 A/B/C/D）は
    icon-ai/ にそのまま保管している。

原画: icon-ai/media-generation-kodate-icon-nico-final-0-7c2cb306-bd52-4efc-821c-606c5fc86d4b.webp
  （1776x1296、C 案をもとに背景をティールへ差し替えた確定版）

手順:
  1. 原画から正方形にクロップする。顔（およそ x 620-1250 / y 180-1010）
     が大きく入り、左のリボンと右の札束も収まる範囲として
     (360, 30, 1490, 1160) を採用した。
  2. 角丸マスクは OS 側が付けるので、画像は正方形いっぱいに描く。

出力: assets/icon/ に実ファイルで置く（このサイトは file:// で開く
ローカル試作のため、シャドバ観測所のような .b64 形式ではなく実ファイルを
使い、build_proto.py が site-proto/assets/icon/ へコピーして参照する）。
再生成: python3 scripts/make_icon.py
"""
import io
import os

from PIL import Image

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(BASE, "assets", "icon")
SRC_DIR = os.path.join(BASE, "icon-ai")
SRC_WEBP = os.path.join(
    SRC_DIR,
    "media-generation-kodate-icon-nico-final-0-7c2cb306-bd52-4efc-821c-606c5fc86d4b.webp")

# クロップ範囲（原画 1776x1296 座標）。顔中心で顔が大きく入り、
# 左ツインテールのリボンと右手の札束も収まる構図。
CROP = (360, 30, 1490, 1160)  # 1130x1130（2026-12-16 ホーム画面で小さく見えるため寄せた）


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    src = Image.open(SRC_WEBP).convert("RGB")
    icon = src.crop(CROP)

    def save(name, size):
        path = os.path.join(OUT_DIR, name)
        icon.resize((size, size), Image.LANCZOS).save(path)
        print(f"{name}: {size}x{size} ({os.path.getsize(path)} bytes)")

    save("icon-512.png", 512)
    save("icon-192.png", 192)
    # maskable: Android adaptive icon 用。無いと Chrome が白背景に縮小配置する
    save("icon-maskable-512.png", 512)
    save("icon-maskable-192.png", 192)
    save("apple-touch-icon.png", 180)
    save("favicon.png", 512)

    ico_buf = io.BytesIO()
    icon.resize((256, 256), Image.LANCZOS).save(
        ico_buf, format="ICO", sizes=[(16, 16), (32, 32), (48, 48)])
    ico_path = os.path.join(OUT_DIR, "favicon.ico")
    with open(ico_path, "wb") as f:
        f.write(ico_buf.getvalue())
    print(f"favicon.ico: ({os.path.getsize(ico_path)} bytes)")

    # 目視確認用プレビュー（シャドバ観測所の慣例に倣い icon-ai/ に置く）
    preview = os.path.join(SRC_DIR, "icon-preview-512.png")
    icon.resize((512, 512), Image.LANCZOS).save(preview)
    icon.resize((48, 48), Image.LANCZOS).save(
        os.path.join(SRC_DIR, "icon-preview-48.png"))
    print(f"preview: {preview}")


if __name__ == "__main__":
    main()
