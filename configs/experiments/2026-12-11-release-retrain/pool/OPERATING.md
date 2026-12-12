# Retrain GPU pools — how to operate them (any session, any person)

Directory: `/pscratch/sd/m/mahf708/ace/configs/experiments/2026-12-11-release-retrain/pool/`

Each pool is one Slurm batch job (`pool.sbatch`, account `e3sm_g`, `regular`, 48 h, neutral name `j<hex>`).
The batch script itself is the driver: it runs on the allocation's first node and polls `tasks/` every 60 s.
Nothing runs on a login node, in cron, or inside an agent session, so a pool keeps working when sessions end.
All state is plain files in this directory; whoever reads this file can take over.

## Look
    bash status.sh                      # pool jobs, heartbeats (age), every task: queued / claimed by <job> / done rc=<n>
    tail state/<jobid>/events.log       # what a pool started/finished
    logs/<task>.<jobid>.log             # a task's stdout/stderr;  logs/pool-<jobid>.out = driver log

## Add work
Drop an executable bash script into `tasks/`, named with a priority prefix (lower runs first), e.g. `tasks/10-atm-s1.sh`:

    #!/bin/bash
    #POOL nodes=4                 # nodes it needs (default 1)
    #POOL backfill=yes            # optional: may start even when a higher-priority task is waiting for nodes
    #POOL min_pool_nodes=24       # optional: only pools at least this big may take it
    # env given: POOL_NODES (comma list), POOL_NNODES, POOL_JOBID, POOL_TASK, POOL_DIR
    srun -N $POOL_NNODES -w $POOL_NODES --ntasks-per-node=4 --gpus-per-node=4 <your command>

Rules: write the file elsewhere and `mv` it in (never edit a task in place once queued). Tasks must be
resumable (training resumes from its checkpoint): when a pool ends at walltime its running tasks die, and the
next pool to start re-queues them (it releases claims whose owner job is gone and that have no `done/` marker).
Strict priority: once a task does not fit the free nodes, later tasks wait unless marked `backfill=yes`.
A task needing more nodes than a pool has is left for a bigger pool.

## Re-run / cancel a task
- Re-run a finished task: `rm done/<task>` and `rm -r claims/<task>`.
- Stop a running task: kill its srun step (`squeue -s -j <pooljob>`, then `scancel <job>.<step>`), then decide as above.
- Remove a queued task: `mv tasks/<task> tasks-retired/`.

## Drain / stop pools
- `touch DRAIN` (all pools) or `touch state/<jobid>/DRAIN` (one pool): start nothing new.
- add `EXIT` next to it: the pool exits once its running tasks finish (frees the nodes; stops billing).
- `scancel <jobid>` ends a pool immediately (running tasks die; they re-queue on the next pool).
- Remember to `rm DRAIN EXIT` before new pools should work.

## Submit more pools
    bash submit.sh <nodes> [extra sbatch args, e.g. -C gpu\&hbm80g or -t 24:00:00]
Records the job in `jobs.tsv`. Use only own job ids; neutral names only (submit.sh does this).
Costs: an idle pool still bills node-hours (e3sm_g). gpu_regular ages priority for only 2 pending jobs per user.

## Tested
12-11 on CPU debug (test*-20261211/): priority order, backfill, 2-node srun across the picked nodes, rc capture,
oversize task skipped, DRAIN+EXIT exit, stale-claim release from a dead owner job.
