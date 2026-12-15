"""Balance LIBERO tasks before GRPO expands each selected row into sibling rollouts."""

import hashlib
import json
import random
from collections import defaultdict


class TaskSampler:
    """One shuffled pass over tasks per round, cycling each task's demos without replacement.

    A loader epoch still has exactly len(dataset) draws. Rounds span epoch boundaries so that
    tasks with many layouts also finish their permutation. Only the global cursor is mutable.
    """

    def __init__(self, extra_info, seed):
        self.seed = seed
        self.rows = defaultdict(list)
        digest = hashlib.sha256()
        for index, info in enumerate(extra_info):
            env = json.loads(info["env"])
            task = (env["suite"], env["task_id"])
            self.rows[task].append(index)
            digest.update(env["demo_key"].encode("ascii"))
        if not self.rows:
            raise ValueError("No demonstration tasks")
        self.identity = (seed, digest.hexdigest())
        self.size = sum(map(len, self.rows.values()))
        self.epoch = self.cursor = 0

    def __len__(self):
        return self.size

    def __iter__(self):
        # Derive permutations by round, independent of worker count and checkpoint timing.
        decks = {}
        while self.cursor < self.size:
            round_id, start = divmod(self.epoch * self.size + self.cursor, len(self.rows))
            tasks = list(self.rows)
            random.Random(f"{self.seed}:{round_id}").shuffle(tasks)
            for task in tasks[start:]:
                rows = self.rows[task]
                cycle, offset = divmod(round_id, len(rows))
                if task not in decks or offset == 0:
                    decks[task] = rows.copy()
                    random.Random(f"{self.seed}:{task}:{cycle}").shuffle(decks[task])
                self.cursor += 1
                yield decks[task][offset]
                if self.cursor == self.size:
                    break
        self.epoch += 1
        self.cursor = 0

    def state_dict(self):
        return dict(identity=self.identity, epoch=self.epoch, cursor=self.cursor)

    def load_state_dict(self, state):
        if state["identity"] != self.identity:
            raise ValueError("CodeMimic seed or ordered demo selection changed. Start a fresh run.")
        self.epoch, self.cursor = state["epoch"], state["cursor"]
