#!/bin/bash
# stop unit $UNIT once $FILE exists (lets the current variant finish, skips the rest of its list)
cd /u/proj/oops; until [ -f "$FILE" ]; do sleep 120; done; systemctl --user stop $UNIT; echo "stopped $UNIT after $FILE $(date)"
