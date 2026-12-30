#!/usr/bin/env bash
# Keep the original Triton commits as the second parent of each subtree merge.
set -euo pipefail

prefix=csrc/triton
repo=https://github.com/triton-lang/triton.git
ref=main
init=0

usage() {
    cat <<'EOF'
Usage: sync_triton.sh [--upstream-repo <url|path>] [--ref <ref>] [--init]

Merge triton-lang/triton main into csrc/triton on the current branch.
Use --ref to select a branch, tag or commit, and --init only for the first import.
Run on a clean topic branch. Do not squash or rebase the resulting merge.
Resolve conflicts normally and run git merge --continue, or git merge --abort.
EOF
}

die() {
    echo "error: $*" >&2
    exit 1
}

while (( $# )); do
    case "$1" in
        --upstream-repo) repo=${2:?missing upstream repository}; shift 2 ;;
        --ref) ref=${2:?missing upstream ref}; shift 2 ;;
        --init) init=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) usage >&2; exit 1 ;;
    esac
done

if [[ -d "$repo" ]]; then
    repo=$(cd "$repo" && pwd)
fi
cd "$(dirname "$0")/.."
git check-ref-format --allow-onelevel "$ref" || die "expected a single ref or SHA"
[[ $(git rev-parse --is-shallow-repository) == false ]] || die "full Git history required"
[[ -z $(git status --porcelain --untracked-files=no) ]] || die "commit or stash tracked changes first"

if (( init )); then
    [[ ! -e "$prefix" ]] || die "$prefix already exists"
else
    [[ -d "$prefix" ]] || die "$prefix not found; use --init for the first import"
    # git subtree add writes its own trailers; subsequent merges use ours.
    merge=$(git log -1 --merges --format=%H --grep="^git-subtree-dir: $prefix$" \
        --grep='^Triton-upstream: ' HEAD)
    [[ -n "$merge" ]] || die "missing Triton subtree history"
    base=$(git rev-parse "$merge^2")
fi

git fetch --no-tags --no-recurse-submodules -- "$repo" "$ref"
target=$(git rev-parse --verify 'FETCH_HEAD^{commit}')
if (( init )); then
    git subtree add --prefix="$prefix" "$target"
elif git merge-base --is-ancestor "$target" HEAD; then
    echo "Triton $target is already included."
else
    git merge-base --is-ancestor "$base" "$target" || die "upstream diverged from $base"
    git subtree merge --prefix="$prefix" "$target" -m "Merge upstream Triton into $prefix

Triton-upstream: $target"
fi
