#!/usr/bin/env bash
# Export only compiler changes, with paths relative to the upstream Triton root.
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: export_triton_patch.sh <commit|base..tip> [--outdir <new-directory>]

Write a mail-ready patch series to stdout, or one file per commit to a new
directory. Only non-merge changes under csrc/triton are included.

Examples:
  scripts/export_triton_patch.sh HEAD --outdir ../triton-patches
  scripts/export_triton_patch.sh main..HEAD | git -C ../triton am --keep-non-patch
EOF
}

die() {
    echo "error: $*" >&2
    exit 1
}

prefix=csrc/triton
outdir=
revision=
while (( $# )); do
    case "$1" in
        --outdir) outdir=${2:?missing output directory}; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        -*) usage >&2; exit 1 ;;
        *)
            [[ -z "$revision" ]] || die "expected one commit or range"
            revision=$1
            shift
            ;;
    esac
done
[[ -n "$revision" ]] || { usage >&2; exit 1; }
if [[ -n "$outdir" && "$outdir" != /* ]]; then
    outdir=$PWD/$outdir
fi
cd "$(dirname "$0")/.."

resolve() {
    git rev-parse --verify --end-of-options "$1^{commit}"
}

case "$revision" in
    *...*) die "use base..tip, not a symmetric difference" ;;
    *..*)
        base=$(resolve "${revision%%..*}")
        tip=$(resolve "${revision#*..}")
        range=$base..$tip
        ;;
    *)
        tip=$(resolve "$revision")
        range=$tip^!
        ;;
esac

# A path-limited '-1 <commit>' can silently pick an older, unrelated patch.
[[ -n $(git rev-list -1 --no-merges "$range" -- "$prefix/") ]] \
    || die "no non-merge changes to $prefix in $revision"
output=(--stdout)
if [[ -n "$outdir" ]]; then
    mkdir "$outdir"
    output=(--output-directory "$outdir")
fi
git format-patch --no-cover-letter --stat --binary --full-index --relative="$prefix" \
    "${output[@]}" "$range" -- "$prefix/"
