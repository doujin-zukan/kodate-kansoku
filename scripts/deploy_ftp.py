#!/usr/bin/env python3
"""FTP差分同期デプロイ（戸建て価格診断サイト）。

site/ の中身を、FTPアカウントの接続先（kodate サブドメインの
ドキュメントルート）直下へ同期する。前回デプロイ時のハッシュ一覧
data/deploy-manifest.json と比較し、変更・追加ファイルだけを
アップロードする。マニフェストにあってローカルから消えたファイルは
削除するが、保護対象 (.user.ini / default_page.png) は触らない。

接続情報は環境変数 FTP_HOST / FTP_USER / FTP_PASSWORD
(GitHub Actions Secrets) から読む。任意で FTP_REMOTE_DIR
(既定 "." = 接続先直下)、FTP_TLS=0 で平文FTPに切替。
--dry-run は接続せず差分だけ表示する。
"""
import argparse
import base64
import ftplib
import hashlib
import json
import os
import sys
import time

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIST = os.path.join(BASE, "site")
MANIFEST = os.path.join(BASE, "data", "deploy-manifest.json")
PROTECTED = {".user.ini", "default_page.png"}


def materialize_b64():
    """*.b64 を元のバイナリファイルへ復元する。

    画像などのバイナリはテキストとしてリポジトリに置き、
    デプロイ時にここで復元してから同期する。.b64 自体は送らない。
    """
    for root, _dirs, files in os.walk(DIST):
        for fn in files:
            if fn.endswith(".b64"):
                src = os.path.join(root, fn)
                dst = src[: -len(".b64")]
                with open(src, "rb") as f:
                    data = base64.b64decode(f.read())
                with open(dst, "wb") as f:
                    f.write(data)
                print(f"  B64 {os.path.relpath(dst, DIST)} ({len(data)} bytes)")


def local_files():
    out = {}
    for root, _dirs, files in os.walk(DIST):
        for fn in files:
            if fn.endswith(".b64"):
                continue
            full = os.path.join(root, fn)
            rel = os.path.relpath(full, DIST).replace(os.sep, "/")
            h = hashlib.sha256()
            with open(full, "rb") as f:
                for chunk in iter(lambda: f.read(65536), b""):
                    h.update(chunk)
            out[rel] = h.hexdigest()
    return out


def load_manifest():
    if os.path.exists(MANIFEST):
        with open(MANIFEST, encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_manifest(state):
    os.makedirs(os.path.dirname(MANIFEST), exist_ok=True)
    tmp = MANIFEST + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, sort_keys=True, indent=0)
        f.write("\n")
    os.replace(tmp, MANIFEST)


def connect():
    host = os.environ["FTP_HOST"]
    user = os.environ["FTP_USER"]
    pw = os.environ["FTP_PASSWORD"]
    if os.environ.get("FTP_TLS", "1") != "0":
        ftp = ftplib.FTP_TLS(host, timeout=60)
        ftp.login(user, pw)
        ftp.prot_p()
    else:
        ftp = ftplib.FTP(host, timeout=60)
        ftp.login(user, pw)
    remote = os.environ.get("FTP_REMOTE_DIR", ".")
    if remote not in (".", ""):
        ftp.cwd(remote)
    return ftp


def ensure_dirs(ftp, rel):
    parts = rel.split("/")[:-1]
    cur = ""
    for p in parts:
        cur = f"{cur}/{p}" if cur else p
        try:
            ftp.mkd(cur)
        except ftplib.error_perm:
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    materialize_b64()
    local = local_files()
    old = load_manifest()
    uploads = [r for r, h in local.items() if old.get(r) != h]
    deletes = [r for r in old if r not in local and r not in PROTECTED]
    print(f"local={len(local)} upload={len(uploads)} delete={len(deletes)}")
    for r in uploads:
        print(f"  UP {r}")
    for r in deletes:
        print(f"  DEL {r}")
    if args.dry_run:
        return 0

    ftp = connect()
    state = dict(old)
    try:
        for rel in uploads:
            ensure_dirs(ftp, rel)
            for attempt in range(3):
                try:
                    with open(os.path.join(DIST, rel), "rb") as f:
                        ftp.storbinary(f"STOR {rel}", f)
                    break
                except Exception as e:  # noqa: BLE001
                    print(f"  retry {rel}: {e}")
                    if attempt == 2:
                        raise
                    time.sleep(3)
                    ftp = connect()
            state[rel] = local[rel]
            save_manifest(state)
        for rel in deletes:
            try:
                ftp.delete(rel)
            except ftplib.error_perm as e:
                print(f"  delete skipped {rel}: {e}")
            state.pop(rel, None)
            save_manifest(state)
    finally:
        try:
            ftp.quit()
        except Exception:  # noqa: BLE001
            pass
    print("deploy done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
