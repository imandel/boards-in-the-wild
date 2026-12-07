#!/bin/bash
# Sourced by match-expand-v3 job scripts. NFS open latency (~0.2 s per file on both shared
# filesystems) dominates per-pair I/O, so each node unpacks two byte-identical archives once
# (flock-serialised) onto local /scratch:
#   * the frozen matcher venv  -> exports PY
#   * the staged photos/renders/render metadata (PAX tar, nanosecond mtimes preserved so the
#     production size/mtime preflight passes) at /scratch/user/mx3-staging-v1, the root that
#     relocated_pairs_local.parquet points at.
mx3_unpack() {
  local archive=$1 dest=$2 compress=$3
  mkdir -p "$(dirname "$dest")"
  (
    flock 9
    if [ ! -f "$dest/.ready" ]; then
      rm -rf "$dest"
      mkdir -p "$dest"
      if [ "$compress" = zstd ]; then tar -I zstd -xf "$archive" -C "$dest"; else tar -xf "$archive" -C "$dest"; fi
      touch "$dest/.ready"
    fi
  ) 9>"$dest.lock"
}
[ -d /scratch ] || { echo "node lacks /scratch" >&2; exit 3; }
MX3_VENV_TAR=${MX3_VENV_TAR:-/data/venvs/match-expand-v3.tar.zst}
MX3_STAGING_TAR=${MX3_STAGING_TAR:-/data/ecad-corpus-runs/match-expand-v3-staging-v1.tar}
if [ -z "${KEEP_NFS_VENV:-}" ] && [ -f "$MX3_VENV_TAR" ]; then
  mx3_unpack "$MX3_VENV_TAR" /scratch/user/mx3-venv-v1 zstd
  PY=/scratch/user/mx3-venv-v1/match-expand-v3/bin/python
fi
if [ -n "${NEED_STAGING:-}" ]; then
  mx3_unpack "$MX3_STAGING_TAR" /scratch/user/mx3-staging-v1 plain
fi
echo "node_local: host=$(hostname) python=$PY staging=${NEED_STAGING:+/scratch/user/mx3-staging-v1}"
