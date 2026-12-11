"""Monte Carlo tree search with UCB1.

Each simulation does four steps:
    1. Selection: from the root, keep picking the child with the highest
           UCB1 = wins / visits + c * sqrt(ln(parent.visits) / visits)
    2. Expansion: add one untried move as a new child.
    3. Simulation (rollout): play moves until the game ends, either random
           or greedy (win now, else block, else random) with rollout="greedy".
    4. Backpropagation: update wins and visits on every node on the path.

After `simulations` iterations, play the MOST-VISITED child of the root.

Each node stores wins for the player who made the move INTO that node
(`mover`), so a parent simply prefers the child with the best win rate.
Draws count as half a win. Pure MCTS: no win/block shortcuts, so the
failure analysis can see what random rollouts miss.
"""

from __future__ import annotations

import math
import random

from ..bitboard import Position
from .base import Agent


class Node:
    __slots__ = ("move", "parent", "mover", "children", "untried", "wins", "visits", "result")

    def __init__(self, move, parent, mover: int, untried: list[int], result=None) -> None:
        self.move = move              # column that led here
        self.parent = parent
        self.mover = mover            # player who played `move`
        self.children: list[Node] = []
        self.untried = untried        # moves not expanded yet
        self.wins = 0.0
        self.visits = 0
        self.result = result          # winner (1/2) or 0 if this node ends the game


class MCTSAgent(Agent):
    name = "mcts"

    def __init__(self, simulations: int = 1000, c: float = math.sqrt(2), seed: int | None = None,
                 rollout: str = "random") -> None:
        super().__init__()
        self.simulations = simulations
        self.c = c
        self.rollout = rollout
        self.rng = random.Random(seed)
        self.name = f"mcts(n={simulations}{'' if math.isclose(c, math.sqrt(2)) else f',c={c:g}'}{',greedy' if rollout == 'greedy' else ''})"
        self.last_root: Node | None = None   # kept for analysis (visit counts per move)

    def get_move(self, board, player) -> int:
        root_pos = Position.from_board(board)
        root = Node(None, None, 3 - player, self._shuffled(root_pos.legal_moves()))
        for _ in range(self.simulations):
            self.nodes += 1
            pos = root_pos.copy()
            node = self.select(root, pos)
            node = self.expand(node, pos)
            result = node.result if node.result is not None else self.simulate(pos)
            self.backpropagate(node, result)
        self.last_root = root
        return max(root.children, key=lambda n: n.visits).move

    def _shuffled(self, moves: list[int]) -> list[int]:
        self.rng.shuffle(moves)
        return moves

    def select(self, node: Node, pos: Position) -> Node:
        """Walk down fully expanded nodes by UCB1, playing the moves on `pos`."""
        while node.result is None and not node.untried and node.children:
            log_n = math.log(node.visits)
            c = self.c
            node = max(node.children,
                       key=lambda ch: ch.wins / ch.visits + c * math.sqrt(log_n / ch.visits))
            pos.play(node.move)
        return node

    def expand(self, node: Node, pos: Position) -> Node:
        """Add one untried child (unless the node ends the game)."""
        if node.result is not None or not node.untried:
            return node
        col = node.untried.pop()
        mover = pos.player
        pos.play(col)
        if pos.last_mover_won():
            result = mover
        elif pos.is_full():
            result = 0
        else:
            result = None
        child = Node(col, node, mover, [] if result is not None else self._shuffled(pos.legal_moves()), result)
        node.children.append(child)
        return child

    def _greedy_move(self, pos: Position) -> int:
        """Rollout policy: win now, else block, else random."""
        moves = pos.legal_moves()
        me = pos.player
        opp = 3 - me
        for col in moves:
            if pos.wins_with(col, me):
                return col
        for col in moves:
            if pos.wins_with(col, opp):
                return col
        return self.rng.choice(moves)

    def simulate(self, pos: Position) -> int:
        """Playout from `pos` (random or greedy, see self.rollout). Returns the winner (1 or 2) or 0 for a draw."""
        choice = self.rng.choice
        while True:
            if self.rollout == "greedy":
                col = self._greedy_move(pos)
            else:
                col = choice(pos.legal_moves())
            pos.play(col)
            if pos.last_mover_won():
                return 3 - pos.player
            if pos.is_full():
                return 0

    def backpropagate(self, node: Node, result: int) -> None:
        while node is not None:
            node.visits += 1
            if result == 0:
                node.wins += 0.5
            elif result == node.mover:
                node.wins += 1.0
            node = node.parent
