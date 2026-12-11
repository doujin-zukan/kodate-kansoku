# 戸建て価格診断サイト（kodate.kurousagi-investor.com）

TX（つくばエクスプレス）・総武線沿線の戸建て価格を、国土交通省「不動産情報ライブラリ」の
実取引価格から「土地値＋建物残存価値」で診断する静的サイト。

- `site/` — 生成済みサイト一式（この中身がそのままドキュメントルートへデプロイされる）
- `scripts/deploy_ftp.py` — FTP差分同期デプロイ（Secrets: FTP_HOST / FTP_USER / FTP_PASSWORD）
- `.github/workflows/deploy.yml` — 手動実行でデプロイ＋マニフェストをコミット
- `data/deploy-manifest.json` — デプロイ済みファイルのハッシュ一覧（ワークフローが更新）

生成元（データ取得・集計・HTML生成）はワークスペース側の
`~/workspace/kodate-shindan/`（scripts/fetch_api.py・fetch_sobu_api.py → scripts/build_prod.py）。
データは四半期ごとに更新し、生成し直した `site/` をこのリポジトリへ反映して
ワークフローを手動実行する。
