#!/usr/bin/env bash
# Jaithon vs C scoreboard: builds each tests/bench/vsc C bench twice (strict and FMA), checks outputs, times all three in CPU cycles, prints ratios and writes results-<date>.json.
# Usage: scripts/bench/vsc.sh [bench ...]   env: RUNS (default 3), JAITHON (default ./jaithon). macOS only (cycles come from /usr/bin/time -l).
set -euo pipefail

root="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$root"
jaithon="${JAITHON:-./jaithon}"
runs="${RUNS:-3}"
suite="$root/tests/bench/vsc"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

if [[ ! -x "$jaithon" ]]; then
    make -j16
fi

strict_flags=(-O3 -mcpu=native -ffp-contract=off)
default_flags=(-O3 -mcpu=native)

cycles() {
    local i out vals=()
    for ((i = 0; i < runs; i++)); do
        out="$( { /usr/bin/time -l "$@" >/dev/null; } 2>&1 || true )"
        vals+=("$(awk '/cycles elapsed/ {print $1}' <<<"$out")")
    done
    printf '%s\n' "${vals[@]}" | sort -n | awk '{a[NR]=$1} END {print a[int((NR+1)/2)]}'
}

same_output() {
    perl -e '
        my ($fa, $fb, $tol) = @ARGV;
        open(my $A, "<", $fa) or exit 1; open(my $B, "<", $fb) or exit 1;
        my @a = <$A>; my @b = <$B>;
        exit 1 if @a != @b;
        my $num = qr/^-?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?$/;
        for my $i (0 .. $#a) {
            my @x = split " ", $a[$i]; my @y = split " ", $b[$i];
            exit 1 if @x != @y;
            for my $j (0 .. $#x) {
                next if $x[$j] eq $y[$j];
                exit 1 unless $x[$j] =~ $num && $y[$j] =~ $num && ($x[$j] =~ /[.eE]/ || $y[$j] =~ /[.eE]/);
                my $m = abs($x[$j]) > abs($y[$j]) ? abs($x[$j]) : abs($y[$j]);
                exit 1 if abs($x[$j] - $y[$j]) > $tol * ($m > 1e-300 ? $m : 1e-300);
            }
        }
        exit 0;' "$1" "$2" "$3"
}

header() {
    sed -n 's/^#: vsc //p' "$1" | head -1 | tr ' ' '\n' | sed -n "s/^$2=//p"
}

if (($#)); then
    names=("$@")
    partial=1
else
    names=()
    for d in "$suite"/*/; do names+=("$(basename "$d")"); done
    partial=0
fi

rows="$tmp/rows.tsv"
: > "$rows"
printf "%-16s %-8s %-6s %11s %11s %11s %8s %8s  %s\n" bench category typed jai_Mcyc Cstrict_Mcyc Cdef_Mcyc vs_strict vs_def match

for name in "${names[@]}"; do
    dir="$suite/$name"
    [[ -f "$dir/$name.jai" && -f "$dir/$name.c" ]] || { echo "unknown bench: $name" >&2; exit 1; }
    cat="$(header "$dir/$name.jai" category)"
    typed="$(header "$dir/$name.jai" typed)"
    tol="$(header "$dir/$name.jai" tol)"
    tol="${tol:-1e-9}"

    clang "${strict_flags[@]}" -o "$tmp/$name.strict" "$dir/$name.c" -lm
    clang "${default_flags[@]}" -o "$tmp/$name.default" "$dir/$name.c" -lm
    "$tmp/$name.strict" > "$tmp/$name.c.out"

    status=match
    if ! "$jaithon" run "$dir/$name.jai" > "$tmp/$name.j.out" 2> "$tmp/$name.j.err"; then
        status=CRASH
        echo "--- $name crashed:" >&2; tail -5 "$tmp/$name.j.err" >&2
    elif ! same_output "$tmp/$name.c.out" "$tmp/$name.j.out" "$tol"; then
        status=MISMATCH
        echo "--- $name C:" >&2; head -5 "$tmp/$name.c.out" >&2
        echo "--- $name jaithon:" >&2; head -5 "$tmp/$name.j.out" >&2
    fi

    cs="$(cycles "$tmp/$name.strict")"
    cd_="$(cycles "$tmp/$name.default")"
    cj="$(cycles "$jaithon" run "$dir/$name.jai")"
    read -r rs rd < <(awk -v j="$cj" -v s="$cs" -v d="$cd_" 'BEGIN {printf "%.3f %.3f\n", j / s, j / d}')
    printf "%-16s %-8s %-6s %11.1f %11.1f %11.1f %8.2f %8.2f  %s\n" "$name" "$cat" "$typed" \
        "$(awk -v x="$cj" 'BEGIN {print x / 1e6}')" "$(awk -v x="$cs" 'BEGIN {print x / 1e6}')" \
        "$(awk -v x="$cd_" 'BEGIN {print x / 1e6}')" "$rs" "$rd" "$status"
    printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" "$name" "$cat" "$typed" "$cj" "$cs" "$cd_" "$rs" "$rd" "$status" >> "$rows"
done

echo
awk -F'\t' '
    function gm(sum, n) { return n ? exp(sum / n) : 0 }
    $9 == "match" {
        n++; ls += log($7); ld += log($8)
        cn[$2]++; cls[$2] += log($7); cld[$2] += log($8)
        if ($7 < 1.0) ws++
        if ($8 < 1.0) wd++
    }
    $9 != "match" { bad++ }
    END {
        printf "%-10s %5s %14s %12s\n", "category", "n", "geomean/strict", "geomean/def"
        fflush()
        for (c in cn) printf "%-10s %5d %14.3f %12.3f\n", c, cn[c], gm(cls[c], cn[c]), gm(cld[c], cn[c]) | "sort"
        close("sort")
        printf "%-10s %5d %14.3f %12.3f\n", "overall", n, gm(ls, n), gm(ld, n)
        printf "jaithon wins (ratio < 1.0): %d of %d vs strict, %d of %d vs default", ws, n, wd, n
        if (bad) printf "  (%d crashed or mismatched, excluded)", bad
        printf "\n"
    }' "$rows"

echo
echo "worst 5 vs C strict:"
awk -F'\t' '$9 == "match" {printf "  %-16s %8.2f\n", $1, $7}' "$rows" | sort -k2 -n -r | head -5
echo "worst 5 vs C default:"
awk -F'\t' '$9 == "match" {printf "  %-16s %8.2f\n", $1, $8}' "$rows" | sort -k2 -n -r | head -5

stamp="$(date +%F)"
out="$suite/results-$stamp.json"
((partial)) && out="$suite/results-$stamp-partial.json"
awk -F'\t' '{printf "{\"bench\":\"%s\",\"category\":\"%s\",\"typed\":\"%s\",\"jai_cycles\":%s,\"c_strict_cycles\":%s,\"c_default_cycles\":%s,\"ratio_strict\":%s,\"ratio_default\":%s,\"status\":\"%s\"}\n", $1, $2, $3, $4, $5, $6, $7, $8, $9}' "$rows" |
    jq -s --arg date "$stamp" --argjson runs "$runs" '{date: $date, runs: $runs, machine: "Apple M5 Max", results: .}' > "$out"
echo
echo "wrote $out"
