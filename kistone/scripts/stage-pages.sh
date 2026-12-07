#!/usr/bin/env bash
# Build KiStone and assemble the Cloudflare Pages site in build/pages/.
#
#   scripts/stage-pages.sh                 # build + stage
#   python3 -m http.server 8771 --directory build/pages   # test it locally
#
# Deploy to Cloudflare Pages (any account; set CLOUDFLARE_ACCOUNT_ID if you have several):
#   wrangler pages deploy build/pages --project-name <project> --branch main
#
# The registration worker (web/registration/*.js) and the XFeat model are loaded
# at runtime, not bundled, so they must be copied. Cloudflare Pages answers
# missing paths with an HTML fallback, so a missing worker file fails at runtime
# rather than with a 404; check_file below guards against that.
set -euo pipefail
cd "$(dirname "$0")/.."

OUT=build/pages
bun web/build.mjs
rm -rf "$OUT"
mkdir -p "$OUT/web/registration"

cat > "$OUT/index.html" <<'HTML'
<!doctype html>
<meta charset="utf-8">
<title>KiStone</title>
<meta http-equiv="refresh" content="0; url=/web/index.html">
<link rel="canonical" href="/web/index.html">
<a href="/web/index.html">Open KiStone</a>
HTML

cp web/index.html web/bundle.js web/bundle.js.map web/config.json "$OUT/web/"
cp -R web/fonts web/models "$OUT/web/"
cp web/registration/*.js "$OUT/web/registration/"
cp -R boards images "$OUT/"

check_file() { [ -s "$OUT/$1" ] || { echo "missing $OUT/$1" >&2; exit 1; }; }
for f in web/registration/relock-worker.js web/registration/relock.js web/registration/xfeat.js \
         web/registration/ort.js web/models/xfeat_learn_steer_rgb01.onnx web/models/steerer.json \
         "boards/Adafruit-ItsyBitsy-RP2040/Adafruit ItsyBitsy RP2040.kicad_pcb"; do
  check_file "$f"
done

echo "staged $(find "$OUT" -type f | wc -l | tr -d ' ') files, $(du -sh "$OUT" | cut -f1) in $OUT"
