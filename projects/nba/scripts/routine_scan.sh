#!/usr/bin/env bash
# One scheduled run: update results and closing prices, scan and archive, back up the archive.
#
#   scripts/routine_scan.sh REPORT_DIR BACKUP_DIR [--daily]
#
# The scan looks 48 hours ahead and is saved as REPORT_DIR/YYYY-MM-DD-HHMM-scan.md
# (UTC; times inside it are Beijing time). Since 2026-12-07 every rule in it is
# paper trading, not advice (docs/results/paper.md): the first version's, totals
# model B's (scan --totals-b, which reads data/history.sqlite, data/injuries.sqlite
# and data/early_totals/) and following DraftKings on spreads (scan --spreads-paper).
# Each records what it would buy at the ask; the review settles it.
# Since 2026-12-07 the scan also records the player model (scan --players: each
# game's margin and chance of winning from every player's rating, what each absence
# costs, and the paper rule of following the model when it is 3 points from
# Polymarket; docs/preregistration/players.md; since 2026-12-22 also on game totals,
# when it is 4 points away; docs/preregistration/players-total.md) and the AI's
# reading of the news
# (scan --morale; docs/preregistration/news-morale.md; with scan --own also added to the
# own model's spreads, as a paper rule of its own since 2026-12-29:
# docs/preregistration/own-spread-news.md), and with the player model
# each of the three earlier rules runs a second time beside the original, its lines
# first moved part of the way to the model's (scan --with-players, recorded under
# rules of their own; docs/preregistration/with-players.md). The first scan with it
# works out the model's totals of the past games the movement model learns from,
# a few minutes once; they are kept in the archive. Since 2026-12-07 the player
# model also has glm-5.3-flash read the injury news of the regulars in the next
# 36 hours' games into whether each plays, and goes by it when it says something
# the official report does not (src/nbapoly/newsplay.py): with the same key, at
# most 30 new readings and 4 minutes a scan, each kept in the archive and not
# read again. Before the scan the news of
# all 30 teams is read (morale collect) and scored by Zhipu's glm-5.3-flash on
# the GLM Coding Plan (morale score, which skips while open.bigmodel.cn cannot be
# reached with the key: BACKUP_DIR/glm_key, a network secret of the cloud
# environment, or NBAPOLY_GLM_API_KEY; without one the articles wait). Never set ANTHROPIC_API_KEY in the cloud environment: Claude Code would
# bill its own work to it.
# Before every scan the game history is brought up to date (the ESPN summaries of
# newly finished games, loaded into data/history.sqlite), so that the player model
# knows every game that started three hours before it. --daily also backs that up,
# cuts its stints, and fetches the injury reports and Polymarket totals price
# records model B's registered test is scored with.
# After the backup it rewrites the ledger of every paper bet on record, settled
# (REPORT_DIR/模拟盘账本.md, and 模拟盘账本.csv with every record for backtesting).
# A database missing from data/ is first put back from BACKUP_DIR; when the archive
# cannot be, the run stops with exit status 1 and prints no report. A backup is never
# replaced by a copy less than half its size (backup_db.py says "backup refused").
# Runs do not overlap: one that finds another still going after 15 minutes prints
# "another run is still going: skipped" and stops, with exit status 0 and no report.
# The run goes on past a step that failed, but ends with exit status 1 when that step was
# the results (ingest), the scan, the archive's backup or the ledger: a caller that looks
# only at the status (poly health) then knows that something is missing.
# Ends by printing the report's path and its first lines, which say how many
# games and outcomes were checked and how many paper bets each rule made.
set -uo pipefail
cd "$(dirname "$0")/.."
reports=${1:?report directory}
backup=${2:?backup directory}
daily=${3:-}
failed=0
stamp=$(date -u +%Y-%m-%d-%H%M)
mkdir -p "$reports" "$backup" data

# One run at a time on data/: two scheduled runs, or one and a scan by hand, would wait on
# each other's writes to the archive and share the ledger's scratch files. A run that
# cannot have data/ within 15 minutes says so and leaves the work to the next one (the
# lock goes with the run that holds it, however it ends). Without flock, no lock.
if command -v flock > /dev/null; then
  exec 9> data/.routine.lock
  if ! flock -w 900 9; then
    echo "another run is still going: skipped"
    exit 0
  fi
fi

# A container that comes up without its databases (a new one, or one whose restore did not
# work) gets them back from BACKUP_DIR first: copied, checked, and only then put in place
# (scripts/backup_db.py). A scan without the archive would record again every game it has
# recorded, so when the archive cannot be restored the run stops here, before anything is
# scanned, backed up or rewritten; there is no "report:" line then.
# One whose copy is older than the backup (another container has run since) takes the
# newer one over first, and keeps its own beside it: it would otherwise scan from an old
# archive and could not back up at the end.
for name in nbapoly history injuries; do
  if [ -e "$backup/$name.sqlite" ]; then
    if python scripts/backup_db.py --restore --if-behind --settle 0 \
        "$backup/$name.sqlite" "data/$name.sqlite" > data/last_restore.log 2>&1; then
      if grep -q '^restored' data/last_restore.log; then
        echo "restored data/$name.sqlite from the backup"
        grep '^kept' data/last_restore.log
      fi
    elif [ "$name" = nbapoly ]; then
      echo "archive restore failed:"; tail -3 data/last_restore.log
      exit 1
    else
      echo "$name restore failed:"; tail -3 data/last_restore.log
    fi
  fi
done

if ! python -m nbapoly ingest --db data/nbapoly.sqlite > data/last_ingest.log 2>&1; then
  echo "ingest failed:"; tail -3 data/last_ingest.log
  failed=1
fi
# The ingest succeeds when only some closing prices could be read, and picks the rest up
# next time; say so here, so that a source that keeps failing does not go unseen.
grep -h '收盘价这次没取全' data/last_ingest.log | sed 's/^/closing prices incomplete: /'
grep -h '结算这次没取全' data/last_ingest.log | sed 's/^/payouts incomplete: /'

# The current season's games that finished since the last run go into data/history.sqlite
# before the scan, every run: the player model uses every game that started three hours
# before it (docs/preregistration/players.md), and when this ran once a day, after the
# evening scan, the night's scans went without the night before. Each step gets 3 minutes
# (ESPN can be slow, and the scan does not wait longer); a failure of either is said and
# the run goes on. A summary is saved whole or not at all, and whatever was saved is
# loaded, now or next time. Games loaded already are not fetched again (--skip-loaded),
# though data/espn_raw/ is not backed up. Without data/history.sqlite there is nothing to
# update: the scan says 缺数据文件, and the history is not started afresh from one season.
season=$(python -c 'from datetime import datetime, timezone
from nbapoly.history import season_of
print(season_of(datetime.now(timezone.utc)))')
limit=""
if command -v timeout > /dev/null; then limit="timeout 180"; fi
history_step() {  # history_step ACTION [OPTIONS...]
  $limit python -m nbapoly history "$@" >> data/last_history.log 2>&1
  local status=$?
  if [ "$status" -ne 0 ]; then
    echo "history update failed:"
    if [ "$status" -eq 124 ]; then
      echo "history $1 was stopped after 180 s"
    else
      tail -3 data/last_history.log
    fi
  fi
}
: > data/last_history.log
if [ -s data/history.sqlite ]; then
  history_step fetch --first-season "$season" --skip-loaded data/history.sqlite
  history_step load --first-season "$season"
else
  echo "history update failed:"; echo "data/history.sqlite is missing"
fi

# The Zhipu key for news scoring is kept in the project's data folder, never in this
# repository: BACKUP_DIR/glm_key, read here when the environment has none.
if [ -z "${NBAPOLY_GLM_API_KEY:-}" ] && [ -s "$backup/glm_key" ]; then
  NBAPOLY_GLM_API_KEY=$(tr -d '[:space:]' < "$backup/glm_key")
  export NBAPOLY_GLM_API_KEY
fi

if ! python -m nbapoly morale collect --db data/nbapoly.sqlite > data/last_morale.log 2>&1; then
  echo "news collection failed:"; tail -3 data/last_morale.log
fi
if ! python -m nbapoly morale score --db data/nbapoly.sqlite >> data/last_morale.log 2>&1; then
  echo "news scoring failed:"; tail -3 data/last_morale.log
fi

# Since 2026-12-08 Ak does not want DraftKings used (docs/results/paper.md): the rules
# that price with its line record nothing more, their records are kept, and their
# registered checks are called off. Off are the first version (--no-first), totals
# model B (--totals-b), following DraftKings on spreads (--spreads-paper) and the three
# versions of those with the player model (--with-players). Their place is taken by a
# model of our own (--own, docs/preregistration/own-model.md): every outcome is priced
# from the player model's margin and points, moved toward Polymarket's main lines, and
# its own paper rule records each game once; the first version records nothing with it.
# Beside it two paper rules with new algorithms record: on totals since 2026-12-23
# (docs/preregistration/own-total-form.md), on spreads since 2026-12-29
# (docs/preregistration/own-spread-form.md).
# Since 2026-12-29 three models also record each side's points against Polymarket's team
# totals: our own, the two new algorithms together, and the player model
# (docs/preregistration/team-totals.md). Those are listed on the day of the game only,
# about 13:07 UTC, so a scan before that says "还没挂出" and leaves them to a later one.
report="$reports/$stamp-scan.md"
if ! python -m nbapoly scan --bankroll 1000 --hours 48 --db data/nbapoly.sqlite --own \
    --players --morale --tz Asia/Shanghai \
    > "$report" 2> data/last_scan.err; then
  echo "scan failed:"; tail -5 data/last_scan.err; tail -5 "$report"
  failed=1
fi

if [ "$daily" = "--daily" ]; then
  if [ -s data/history.sqlite ]; then
    python scripts/backup_db.py data/history.sqlite "$backup/history.sqlite" || echo "history backup failed"
  fi
  # The player model's stints of every game loaded (each scan cuts those of new games too).
  if ! python -m nbapoly players stints > data/last_stints.log 2>&1; then
    echo "stints update failed:"; tail -3 data/last_stints.log
  fi
  # Totals model B learns its movement model each month from every game Polymarket
  # priced: keep the official injury reports of the last days' scans and the price
  # records of the totals markets that closed, and back both up.
  since=$(date -u -d '3 days ago' +%Y-%m-%d)
  today=$(date -u +%Y-%m-%d)
  if ! python -m nbapoly injuries fetch --from "$since" --to "$today" > data/last_injuries.log 2>&1; then
    echo "injury reports update failed:"; tail -3 data/last_injuries.log
  fi
  if ! python scripts/early_totals.py fetch --db data/nbapoly.sqlite --since "$since" \
      > data/last_early_totals.log 2>&1; then
    echo "totals price records update failed:"; tail -3 data/last_early_totals.log
  fi
  if [ -s data/injuries.sqlite ]; then
    python scripts/backup_db.py data/injuries.sqlite "$backup/injuries.sqlite" || echo "injuries backup failed"
  fi
  if [ -d data/early_totals ]; then
    { tar -czf "$backup/early_totals.tar.gz.new" -C data early_totals \
      && mv "$backup/early_totals.tar.gz.new" "$backup/early_totals.tar.gz"; } \
      || echo "totals price records backup failed"
  fi
fi

# The archive only grows (some 10 MB a day): past 500 MB the backup says so on a line of its
# own, with how long the copy took, so that the time to back it up another way is seen coming.
if ! python scripts/backup_db.py --warn-over 500 data/nbapoly.sqlite "$backup/nbapoly.sqlite"; then
  echo "archive backup failed"
  failed=1
fi

# The ledger (src/nbapoly/ledger.py): every paper bet on record, settled, rewritten after
# every scan beside the reports, and every record, bet or not, as CSV for backtesting.
if python -m nbapoly ledger --db data/nbapoly.sqlite --tz Asia/Shanghai \
    --csv "$reports/.ledger.csv.tmp" > "$reports/.ledger.md.tmp" 2> data/last_ledger.err; then
  mv -f "$reports/.ledger.md.tmp" "$reports/模拟盘账本.md"
  mv -f "$reports/.ledger.csv.tmp" "$reports/模拟盘账本.csv"
else
  echo "ledger failed:"; tail -3 data/last_ledger.err
  failed=1
  rm -f "$reports/.ledger.md.tmp" "$reports/.ledger.csv.tmp"
fi
echo "report: $report"
sed -n '1,3p' "$report"
exit "$failed"
