# Why it is built this way

The choices that shaped the project, what else was considered, and what each one costs.

### 1. A model grades, agents explain
Asking an LLM to grade every incident would be slow and costly, and it was worse here. In earlier trials the agents could overrule
the model, and they broke more correct grades than they fixed (7 against 3 in the first trial, 5 against 2 in the second:
`results/phase2/crew_eval_run1.json`, `crew_eval_run2.json`). Now they keep the model's grade and send a confident disagreement
to a person. **Cost:** the agents cannot fix the model's mistakes by themselves.

### 2. The threshold for closing incidents is calculated
A fixed cut-off such as 5% was the first idea. Instead it is calculated on validation data so that at most 1% of real attacks are
closed, with 95% confidence. An earlier version without that safety margin went over the limit on the test data.
An incident with several detectors is closed only if each detector's alerts, scored alone, would be closed too: otherwise a few
noisy alerts hide a real attack ([results.md](results.md#next-model-and-drift)).
**Cost:** fewer incidents are closed, and the limit can still be exceeded on unusual stretches of traffic.

### 3. Approvals are written down before anything runs
A decision goes into its own table first, and only that table is counted. A crash, a lost database connection or two people
clicking at once cannot run an action that was not approved, or run one twice. **Cost:** more code than resuming the agent
workflow directly, and the most heavily tested part of the project.

### 4. Postgres is also the queue
Jobs wait in a table and workers claim them with `SKIP LOCKED`. That leaves one system to run, back up and restore instead of two.
**Cost:** it would not suit very high volumes.

### 5. Free hosting, with Kubernetes proven in CI
The live app is one process on a Hugging Face Space with a Neon database. The Helm chart and Terraform code are tried on every push
on a cluster that exists for a few minutes: install, upgrade, rollback, recovery. **Cost:** no cluster runs all the time, so there
is no long-term experience with one. The worker sleeps when idle to stay within the database's free hours, so work queued by
another process can wait up to 30 minutes.

### 6. An injection classifier that runs locally
Three open classifiers were compared on the same attacks and harmless texts. The one that caught the most was chosen, although it
also flags some harmless security texts ([results.md](results.md#agent-crew-and-guardrails)). A false alarm costs a person a look;
a miss could mislead the agents. **Cost:** some cases reach a person without need.

### 7. Macro-F1 is the main number
Most incidents are harmless, so plain accuracy would reward a model that misses attacks. Macro-F1 counts the three grades equally
and is what the dataset's authors recommend. **Cost:** it does not say which mistakes hurt most, so missed attacks are reported
next to it.
