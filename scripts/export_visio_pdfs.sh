#!/usr/bin/env bash
# Export all 4 MorphServe native OpenXML Visio (.vsdx) diagrams to vector PDFs
# with embedded ArialMT / Arial-BoldMT via LibreOffice headless + isolated fontconfig.
# Strictly enforces the WSL memory safety gate before launching LibreOffice.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# 1. WSL Memory Safety Gate (AGENTS.md mandatory rule)
MEM_AVAIL=$(free -m | awk '/^Mem:/ {print $7}')
SWAP_FREE=$(free -m | awk '/^Swap:/ {print $4}')
echo "[mem-gate] MemAvailable=${MEM_AVAIL} MiB, SwapFree=${SWAP_FREE} MiB"
if (( MEM_AVAIL < 1536 || SWAP_FREE < 512 )); then
    echo "[BLOCKED] WSL memory safety gate tripped (require MemAvailable>=1536 MiB and SwapFree>=512 MiB)." >&2
    echo "          Free memory/swap or run this export inside a cluster container / after freeing WSL RAM." >&2
    exit 2
fi

if ! command -v libreoffice >/dev/null 2>&1; then
    echo "[ERROR] libreoffice not found in PATH." >&2
    exit 1
fi

TARGETS=(
    "figure/01-introduction/visio/fig1_intro_paradigm.vsdx:figure/01-introduction/fig1_intro_paradigm.pdf"
    "figure/02-background/visio/fig2_cptg_models.vsdx:figure/02-background/fig2_cptg_models.pdf"
    "figure/04-design/visio/fig4_architecture.vsdx:figure/04-design/fig4_architecture.pdf"
    "figure/04-design/visio/fig5_tripool_preempt.vsdx:figure/04-design/fig5_tripool_preempt.pdf"
)

TMP_BASE="$(mktemp -d -t morphserve_visio_fc_XXXXXX)"
trap 'rm -rf "${TMP_BASE}"' EXIT

FONT_CACHE="${TMP_BASE}/fontcache"
LO_PROFILE="${TMP_BASE}/lo_profile"
OUT_STAGE="${TMP_BASE}/pdf_out"
FONTS_CONF="${TMP_BASE}/fonts.conf"
mkdir -p "${FONT_CACHE}" "${OUT_STAGE}"

cat > "${FONTS_CONF}" <<EOF
<?xml version="1.0"?>
<!DOCTYPE fontconfig SYSTEM "fonts.dtd">
<fontconfig>
  <dir>${REPO_ROOT}</dir>
  <dir>/usr/share/fonts</dir>
  <cachedir>${FONT_CACHE}</cachedir>
</fontconfig>
EOF

export FONTCONFIG_FILE="${FONTS_CONF}"
fc-cache -f >/dev/null 2>&1 || true

for item in "${TARGETS[@]}"; do
    src_rel="${item%%:*}"
    dst_rel="${item##*:}"
    src="${REPO_ROOT}/${src_rel}"
    dst="${REPO_ROOT}/${dst_rel}"

    if [[ ! -f "${src}" ]]; then
        echo "[ERROR] Missing VSDX input: ${src}" >&2
        exit 1
    fi

    echo "[export] ${src_rel} -> ${dst_rel}"
    libreoffice \
        "-env:UserInstallation=file://${LO_PROFILE}" \
        --headless \
        --convert-to pdf \
        --outdir "${OUT_STAGE}" \
        "${src}" >/dev/null

    staged="${OUT_STAGE}/$(basename "${src%.vsdx}.pdf")"
    cp -f "${staged}" "${dst}"

    if command -v pdffonts >/dev/null 2>&1; then
        fonts_out="$(pdffonts "${dst}")"
        echo "${fonts_out}"
        if echo "${fonts_out}" | tail -n +3 | awk '{print $1}' | sed 's/^[^+]*+//' | grep -vqE '^(ArialMT|Arial-BoldMT)$'; then
            echo "[ERROR] Non-Arial font detected in ${dst}!" >&2
            exit 1
        fi
    fi
    if command -v pdfinfo >/dev/null 2>&1; then
        pdfinfo "${dst}" | grep -E "Page size|Pages" || true
    fi
done

echo "[OK] Exported and verified all 4 Visio PDFs."
