#!/bin/bash
# Launch and check helper agents (opencode CLI; codex optional) from a main Claude session.
#
#   bash fleet.sh launch <TITLE> <model> <task.md>   # checks the paths named in task.md exist, then starts detached
#   bash fleet.sh status                              # one line per agent log: alive?, rate limits, last words
#   bash fleet.sh verdicts <dir>                      # first verdict word (GO / MAYBE / NO-GO) of each report in dir
#   bash fleet.sh --selftest
#
# env: OC = opencode CLI path (default: opencode-cli on PATH); LOGDIR (default work/agentlogs); WORKDIR (default .)
# Each launch writes $LOGDIR/<title>.log and $LOGDIR/<title>.pid. Re-run `status` instead of watching logs live.
OC=${OC:-opencode-cli}; LOGDIR=${LOGDIR:-work/agentlogs}; WORKDIR=${WORKDIR:-$(pwd)}

paths_in(){ grep -viE 'report:|write (only|to)|output:' "$1" | grep -oE '([A-Za-z]:)?/?([A-Za-z0-9_.-]+/)+[A-Za-z0-9_.*-]+\.(md|py|json|parquet|csv|txt|ipynb|sh)' | sort -u; }   # lines naming outputs are skipped

check_paths(){ bad=0; for p in $(paths_in "$1"); do
    case "$p" in *'*'*) continue;; esac   # globs
    case "$p" in [A-Za-z]:*|/*) q=$p;; *) q=$WORKDIR/$p;; esac   # absolute paths as-is, others from WORKDIR
    [ -e "$q" ] || { echo "MISSING: $p (named in $1)"; bad=1; }
  done; return $bad; }

case "$1" in
  launch)
    t=$2; m=$3; f=$4; mkdir -p "$LOGDIR"
    check_paths "$f" || { echo "fix the task file paths first (the agent would waste its first hour searching)"; exit 1; }
    nohup "$OC" --standalone run -m "$m" --title "$t" --auto --file "$f" \
      "Do the task in the attached file. Work dir is $WORKDIR. Write only where the task says." > "$LOGDIR/$t.log" 2>&1 &
    echo $! > "$LOGDIR/$t.pid"; echo "launched $t ($m) pid $!";;
  status)
    for l in "$LOGDIR"/*.log; do [ -f "$l" ] || continue; t=$(basename "$l" .log)
      pid=$(cat "$LOGDIR/$t.pid" 2>/dev/null); alive=dead
      [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null && alive=alive
      rl=$(grep -cE '429|Too Many Requests|max_wait_ms|rate limit' "$l"); er=$(grep -cE '^.{0,20}Error' "$l")
      last=$(grep -v '^\s*$' "$l" | tail -1 | sed 's/\x1b\[[0-9;]*m//g' | cut -c1-90)
      printf '%-22s %-5s ratelimit=%-3s err=%-3s %s\n' "$t" "$alive" "$rl" "$er" "$last"
    done;;
  verdicts)
    for f in "$2"/*.md; do v=$(head -n 8 "$f" | grep -oE -m1 'NO-GO|MAYBE|GO\b'); echo "${v:-none} $(basename "$f")"; done | sort;;
  --selftest)
    d=$(mktemp -d); mkdir -p "$d/a"; touch "$d/a/x.py"
    printf 'read a/x.py and a/missing.md\n' > "$d/t.md"
    WORKDIR=$d check_paths "$d/t.md" >/dev/null && { echo FAIL; exit 1; }
    printf 'read a/x.py\n' > "$d/t2.md"; WORKDIR=$d check_paths "$d/t2.md" || { echo FAIL2; exit 1; }
    rm -rf "$d"; echo "selftest ok";;
  *) sed -n '2,12p' "$0";;
esac
