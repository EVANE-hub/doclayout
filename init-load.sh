#!/bin/sh
set -e

MODELS_DIR="${MODELS_DIR:-/models}"
HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"

MODELS="
ds4sd/docling-layout-egret-xlarge
ds4sd/docling-layout-egret-large
ds4sd/docling-layout-egret-medium
ds4sd/docling-layout-heron-101
ds4sd/docling-layout-heron
"

log()  { echo "[init-load] $*"; }
warn() { echo "[init-load] WARN: $*" >&2; }
die()  { echo "[init-load] ERROR: $*" >&2; exit 1; }

download_file() {
    local url="$1" dest="$2" attempt=1
    while [ "${attempt}" -le 3 ]; do
        if [ -n "${HF_TOKEN}" ]; then
            curl -fsSL --retry 2 --retry-delay 3 \
                -H "Authorization: Bearer ${HF_TOKEN}" \
                -o "${dest}" "${url}" && return 0
        else
            curl -fsSL --retry 2 --retry-delay 3 \
                -o "${dest}" "${url}" && return 0
        fi
        attempt=$((attempt + 1))
        sleep $((attempt * 5))
    done
    rm -f "${dest}"
    return 1
}

list_model_files() {
    local api_url="${HF_ENDPOINT}/api/models/$1"
    local response
    if [ -n "${HF_TOKEN}" ]; then
        response=$(curl -fsSL -H "Authorization: Bearer ${HF_TOKEN}" "${api_url}" 2>/dev/null)
    else
        response=$(curl -fsSL "${api_url}" 2>/dev/null)
    fi
    [ -z "${response}" ] && return 1
    echo "${response}" | grep -o '"rfilename":"[^"]*"' | sed 's/"rfilename":"//;s/"//'
}

model_is_ready() {
    local model_dir="${MODELS_DIR}/$1"
    [ -f "${model_dir}/.download_complete" ] || return 1
    [ -f "${model_dir}/config.json" ] || return 1
    find "${model_dir}" -maxdepth 2 \( -name "*.safetensors" -o -name "*.bin" \) \
        -type f 2>/dev/null | grep -q . || return 1
}

download_model() {
    local model_id="$1"
    local model_dir="${MODELS_DIR}/${model_id}"
    local done_flag="${model_dir}/.download_complete"

    if model_is_ready "${model_id}"; then
        log "✓ ${model_id} — déjà présent"
        return 0
    fi

    if [ -d "${model_dir}" ] && [ ! -f "${done_flag}" ]; then
        local count
        count=$(find "${model_dir}" -type f ! -name ".*" 2>/dev/null | wc -l | tr -d ' ')
        log "⚠ ${model_id} — incomplet (${count} fichiers), reprise..."
        rm -f "${done_flag}"
    else
        log "↓ ${model_id} — téléchargement..."
    fi

    files=$(list_model_files "${model_id}") || die "API injoignable pour ${model_id}"
    [ -z "${files}" ] && die "Liste vide pour ${model_id}"

    mkdir -p "${model_dir}"
    local total current=0
    total=$(echo "${files}" | wc -l | tr -d ' ')

    for filename in ${files}; do
        current=$((current + 1))
        local dest="${model_dir}/${filename}"
        mkdir -p "$(dirname "${dest}")"
        if [ ! -f "${dest}" ]; then
            download_file "${HF_ENDPOINT}/${model_id}/resolve/main/${filename}" "${dest}" \
                || die "Échec : ${filename}"
        fi
    done

    printf "model_id=%s\ndownloaded_at=%s\n" \
        "${model_id}" "$(date -u +"%Y-%m-%dT%H:%M:%SZ")" > "${model_dir}/.model_info"
    touch "${done_flag}"
    log "✓ ${model_id} — OK (${total} fichiers)"
}

# --- main ---

log "MODELS_DIR=${MODELS_DIR}"
mkdir -p "${MODELS_DIR}"

log "Scan du volume :"
for model in ${MODELS}; do
    if model_is_ready "${model}"; then
        log "  ✓ ${model}"
    elif [ -d "${MODELS_DIR}/${model}" ]; then
        log "  ⚠ ${model} [incomplet]"
    else
        log "  ✗ ${model} [absent]"
    fi
done

errors=0
for model in ${MODELS}; do
    if [ -n "${MODELS_ONLY}" ]; then
        model_name=$(echo "${model}" | cut -d'/' -f2)
        match=0
        IFS=','
        for filter in ${MODELS_ONLY}; do
            case "${model_name}" in *"${filter}"*) match=1 ;; esac
        done
        unset IFS
        [ "${match}" -eq 0 ] && continue
    fi
    download_model "${model}" || { warn "Échec : ${model}"; errors=$((errors + 1)); }
done

if [ "${errors}" -eq 0 ]; then
    log "Tous les modèles sont prêts"
    exit 0
else
    warn "${errors} modèle(s) en erreur"
    exit 1
fi
