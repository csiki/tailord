#!/bin/bash
# HWOPT: start search round $ROUND once >= $NEED healed quick suites exist; then launch the bench and heal queues.
cd /u/proj/oops
until [ $(ls data/hwopt/evals/*_h8m.json 2>/dev/null | wc -l) -ge ${NEED:-4} ]; do sleep 300; done
echo "=== round $ROUND trigger $(date): $(ls data/hwopt/evals/*_h8m.json | wc -l) healed"
.venv/bin/python scripts/hwopt/round.py --round $ROUND --top ${TOP:-7} --min-speed ${MINSPEED:-1.10} > logs/hwopt/round_$ROUND.log 2>&1; echo "round.py rc $?"
systemd-run --user --unit=oops-hwopt-r${ROUND}-bench --working-directory=/u/proj/oops -p MemoryMax=60G -p MemorySwapMax=0 --setenv=PATH=$PATH --setenv=ROUND=$ROUND bash -c "exec bash scripts/queues/hwopt_round_bench.sh >> logs/hwopt/r${ROUND}_bench.log 2>&1 < /dev/null"
systemd-run --user --unit=oops-hwopt-r${ROUND}-heal --working-directory=/u/proj/oops -p MemoryMax=60G -p MemorySwapMax=0 --setenv=PATH=$PATH --setenv=ROUND=$ROUND --setenv=AFTER=${AFTER:-oops-hwopt-heal-r1} bash -c "exec bash scripts/queues/hwopt_round_heal.sh >> logs/hwopt/r${ROUND}_heal.log 2>&1 < /dev/null"
echo "=== round $ROUND queues launched $(date)"
