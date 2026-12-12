"""Count successful aggregate reads using the recorded per-Run checkpoint offsets."""


def count_reads(generators):
    generators = list(generators)
    # A first read after compaction is post-checkpoint, but is not a reread.
    repeats = [sum(n > 0 for n in run.offsets[1:]) for run in generators]
    return {
        "generatorRunsWithCheckpoint": sum(r.checkpoints > 0 for r in generators),
        "readsAfterCheckpoint": sum(n > 0 for r in generators for n in r.offsets),
        "repeatReadsAfterCheckpoint": sum(repeats),
        "runsWithRepeatAfterCheckpoint": sum(n > 0 for n in repeats),
    }
