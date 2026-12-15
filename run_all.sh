#!/bin/sh
# Reruns every experiment in the report, in the order they depend on each other.
# About 3 hours on an Apple M1 Pro. Run it on one machine so times compare.
set -e
cd "$(dirname "$0")"
run() { echo "== $*"; python3 -m "connect4.experiments.$@"; }

run pruning
run round_robin
run evaluation
run evaluation --openings 100 --start 50 --name evaluation_confirm
run improvements
run simulations
run simulations --rollout greedy --name simulations_greedy
run simulations --openings 100 --start 50 --name simulations_confirm
run simulations --openings 100 --start 50 --rollout greedy --name simulations_greedy_confirm
run budget
run budget --openings 100 --start 50 --name budget_confirm --mcts simulations_confirm simulations_greedy_confirm
run accuracy
run accuracy --positions draw --name accuracy_draws
run disagreements --openings 150
run losses

# Times: one agent at a time, so close other programs for this part
run timing
run timing --repeats 2 --agents alphabeta:depth=10,evaluation=window
run budget --replot
run budget --openings 100 --start 50 --name budget_confirm --replot
run equal_time
run equal_time --check
