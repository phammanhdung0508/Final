# Kaggle runs that stay queued and never start

Status: **issue recorded and guard implemented** 2026-11-14, at the user's request ("write this
issue and solution for it, so we dont encounter this issue again in future"). The guard is in
branch `time-gnn`; its use for the time batch waits for the user's launch approval.

## What happens

A run is pushed to Kaggle and Kaggle accepts it. Its status then stays `QUEUED` for hours and
the kernel never starts. GPU quota is not the cause, and neither is another running job.

| Date | Run | What was seen |
|---|---|---|
| 2026-11-09 | Attention run 1 (`amazon4u-attention-train-run-1-ef1fa8b0`) | Queued about 20 hours, never started |
| 2026-11-14 | Time run 1 (`amazon4u-time-train-run-1-fdb9f561`) | Queued about 2 hours with a full 30-hour weekly quota and nothing else running. The user canceled it on the website. Kaggle showed `CANCEL_ACKNOWLEDGED`, then `QUEUED` again |
| 2026-11-14 | Time run 6 (`amazon4u-time-train-run-6-fdb9f561`), the repeat of run 1 | Still queued at the 30-minute limit; the guard gave it up after 31 minutes instead of 3 h 15 min. Its Kaggle settings equal attention run 11's, which started at once, except the kernel name. Two stuck kernels in a row weakens the guess that each is one stuck kernel; a backlog on Kaggle's GPU side that day is as likely |

Every other earlier run left the queue within minutes. The cause is on Kaggle's side and is
not known. After attention run 1, a new kernel with the same settings started at once
(attention run 11 ran in about one hour). After time run 1, the new kernel (run 6) stayed
queued too. So a repeat does not always help, and a GPU backlog on Kaggle's side that day is
a likely cause. That is a guess; we cannot see Kaggle's queue.

## Why it hurt

1. **Time.** The launcher waited for the whole booking plus a 15-minute margin (3 h 15 min for
   a 10,800 s booking) before it gave up. Queue time counted against that wait.
2. **Budget.** A run that fails keeps its full booking in the ledger, because Kaggle might
   still start it later and use GPU time. Two stuck runs cost 6 hours of cap without
   training anything.
3. **No way back.** The final runs need every tuning run collected, and each launcher refuses
   run numbers outside its plan. A replacement run needed a code change and a new approval,
   both times.
4. **Cancel is not reliable.** The Kaggle CLI has no cancel command, only delete. A cancel on
   the website was acknowledged and then the status showed `QUEUED` again.

## What we do now

1. **Give up early.** `amazon4u_profile.launch` takes `queue_limit`. While the kernel is
   still `QUEUED`, the launcher checks every 30 s. If the kernel has not left the queue after
   `queue_limit` seconds, the run fails at stage `queue`. It downloads nothing and never
   re-sends. The time launcher uses `QUEUE_LIMIT_SECONDS = 1800` (30 minutes). Tests:
   `tests/test_amazon4u_time_training.py`, a run still queued at the limit and a run that
   leaves the queue in time.
2. **Check whether it ran later.** A kernel given up in the queue can still start afterwards
   (time run 6 did, and completed). `recover` then collects it with the launch's own checks,
   without a new push. It accepts a `queue`-stage failure as well as a canceled push, and
   records the outcome in `run-N.recovery.json`.
3. **Cancel or delete the stuck kernel on the Kaggle website**, if it has not run. The failure reason says so.
   Check afterwards that it does not show `QUEUED` again; delete it if it does.
4. **Repeat the run under a new run number.** Use the same settings and a new kernel. The old
   run stays recorded as failed, as the project rules require. Attention run 11 repeats
   attention run 1, and time run 6 repeats time run 1 (`REPLACEMENTS` in each launcher).
5. **Size the cap for one stuck run.** A stuck run keeps its booking, so a batch cap should
   leave room for one extra booking. The time batch cap became 12 hours for this reason.

## For the next batch

- Set `queue_limit` in the new launcher from the start.
- Add one spare replacement run number to the plan and its approval, so a stuck run can be
  repeated without a code change. This is a recommendation; the user has not approved it as
  a standing rule.
- Watch the first 30 minutes of each run. If status stays `QUEUED`, expect the guard to stop
  it, then cancel the kernel on the website.

## Related

- `docs/attention-variant-plan.md`, progress table (attention run 1 and run 11).
- `docs/time-gnn-plan.md`, progress (time run 1 and run 6).
- `docs/gpu-ready-kaggle-execution.md`, status tokens the launcher accepts.
