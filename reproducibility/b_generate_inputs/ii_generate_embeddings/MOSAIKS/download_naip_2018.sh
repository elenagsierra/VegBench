#!/usr/bin/env bash
# Download the pinned California NAIP 2018 TIFFs used to build MOSAIKS filters.
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash download_naip_2018.sh --output-dir PATH [--part 0|1|2|3] [--dry-run]

PATH is the 2018 directory; TIFFs go under PATH/ca_060cm_2018/.
By default, process all four bundled wget_files/2018/files_*.txt lists.
--part selects one list (use distinct parts for parallel jobs).
--dry-run prints URL/destination pairs without downloading or creating directories.
Existing nonempty TIFFs are skipped; interrupted .part files are resumed.
Requires Bash and GNU wget. Does not download the footprint shapefile.
EOF
}

fail() {
    printf 'Error: %s\n' "$*" >&2
    exit 1
}

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
output_dir=''
parts=(0 1 2 3)
dry_run=false
while (($#)); do
    case "$1" in
        --output-dir)
            (($# >= 2)) && [[ -n "$2" && "$2" != --* ]] || fail '--output-dir requires a path'
            output_dir=$2
            shift 2
            ;;
        --part)
            (($# >= 2)) && [[ "$2" =~ ^[0-3]$ ]] || fail '--part must be 0, 1, 2, or 3'
            parts=("$2")
            shift 2
            ;;
        --dry-run) dry_run=true; shift ;;
        -h|--help) usage; exit 0 ;;
        *) fail "Unknown argument: $1" ;;
    esac
done
[[ -n "$output_dir" ]] || fail '--output-dir is required (see --help)'
if ! "$dry_run"; then
    command -v wget >/dev/null || fail 'GNU wget is required'
fi

url_prefix='https://naipeuwest.blob.core.windows.net/naip/v002/ca/2018/'
url_pattern='^https://naipeuwest\.blob\.core\.windows\.net/naip/v002/ca/2018/ca_060cm_2018/[0-9]{5}/[A-Za-z0-9_]+\.tif$'
downloaded=0
skipped=0
total=0
for part in "${parts[@]}"; do
    list="$script_dir/wget_files/2018/files_$part.txt"
    [[ -r "$list" ]] || fail "Cannot read $list"
    # Treat the commands as data; resolve destinations under --output-dir.
    while read -r program timestamp output_flag listed_output url extra; do
        [[ "$program" == wget && "$timestamp" == -N && "$output_flag" == -O \
            && -n "$listed_output" && -z "$extra" && "$url" =~ $url_pattern ]] \
            || fail "Invalid download entry in $list: $program $listed_output $url"
        destination="${output_dir%/}/${url#"$url_prefix"}"
        total=$((total + 1))
        if "$dry_run"; then
            printf '%s\t%s\n' "$url" "$destination"
            continue
        fi
        if [[ -s "$destination" ]]; then
            skipped=$((skipped + 1))
            continue
        fi
        mkdir -p -- "$(dirname -- "$destination")"
        printf '[%d] Downloading %s\n' "$total" "$destination" >&2
        # Publish only successful downloads; keep partial data for the next run.
        wget --continue --tries=5 --timeout=60 --output-document="$destination.part" -- "$url"
        [[ -s "$destination.part" ]] || fail "Empty download: $url"
        mv -- "$destination.part" "$destination"
        downloaded=$((downloaded + 1))
    done < "$list"
done
printf 'Entries: %d; downloaded: %d; skipped: %d; dry-run: %s\n' \
    "$total" "$downloaded" "$skipped" "$dry_run" >&2
