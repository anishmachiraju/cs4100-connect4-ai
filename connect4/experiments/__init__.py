"""Experiment scripts. Run each as a module from the repo folder, e.g.

    python3 -m connect4.experiments.pruning
    python3 -m connect4.experiments.round_robin
    python3 -m connect4.experiments.evaluation
    python3 -m connect4.experiments.simulations
    python3 -m connect4.experiments.accuracy
    python3 -m connect4.experiments.budget
    python3 -m connect4.experiments.improvements
    python3 -m connect4.experiments.disagreements
    python3 -m connect4.experiments.losses       (reads the saved games, no new games)

Each writes CSVs and a PNG figure to results/. Pass --help for options
(fewer openings, fewer depths, etc. for quick runs).
"""
