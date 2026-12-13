#!/bin/bash
# Bundle the results of all jobs (tables, summaries, per-query metrics, job logs; no large files)
# into ~/lexstruct_results.tar.gz, a few MB:
#   cd ~/cse881/lexstruct/slurm && bash 99_collect_results.sh
cd "$(dirname "$0")" || exit 1
source ./env.sh
out="$HOME/lexstruct_results.tar.gz"
list="$(mktemp)"
logs="$(mktemp)"
(cd "$WORK" && find runs -type f \( -name '*.csv' -o -name '*.json' \) ! -name program_ids.json -size -100M | sort) > "$list"
(cd "$LEXSTRUCT_HOME/slurm" && find . -maxdepth 1 -type f -name '*.out' | sort) > "$logs"
if [ ! -s "$list" ]; then
  echo "No results found under $WORK/runs yet. Have the jobs finished? (squeue -u \$USER)"
  rm -f "$list" "$logs"
  exit 1
fi
tar czf "$out" -C "$WORK" -T "$list" -C "$LEXSTRUCT_HOME/slurm" -T "$logs"
echo "Wrote $out ($(du -h "$out" | cut -f1); $(wc -l < "$list") result files, $(wc -l < "$logs") job logs)."
echo "Download it with OnDemand (Files) or scp."
rm -f "$list" "$logs"
