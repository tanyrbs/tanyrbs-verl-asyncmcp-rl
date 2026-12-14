# DEC-009 Colab apply snippet for bundle AsyncMCP-RL/local_to_colab/2026-12-14_2119_deeb3e5_stageA_r1
# Drive parent folder: AsyncMCP-RL
# 1) Sync the Drive folder 2026-12-14_2119_deeb3e5_stageA_r1 locally (e.g. /content/uploaded_bundle)
cd /content/uploaded_bundle
sha256sum -c MANIFEST.sha256
# 2) Copy bundle files into the repo root preserving relative paths, then validate:
#    cp -a patches configs src scripts tests docs /content/AsyncMCP-RL-v2/
cd /content/AsyncMCP-RL-v2
python scripts/validate_verl_patch.py --verl-dir "${VERL_DIR:-/content/verl-9cd40aa}"
# expected MANIFEST.sha256 sha256: f2cf672188323e3b81ac9acb7b477155122ecb9595055a2ae59ab0a10b9133b9
