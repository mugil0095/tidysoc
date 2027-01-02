# Runbook: retrain, promote and roll back a model

**Who:** promotion and rollback need role `admin` (on the Space: the Space owner signed in with Hugging Face).
Everything else here is read-only and anyone can look (Model page).

## 1. Make a candidate
1. Optional, people's labels: `python scripts/export_labels.py --out data/labels.parquet` with `DATABASE_URL` set
   in your own shell (the live store). Only labels from analysts and above on GUIDE incidents count; uploads are
   left out.
2. `python -m scripts.retrain --version <new> --train data/processed/train.parquet --production models/<current>
   [--labels data/labels.parquet]`: all of GUIDE's training data, about 16 min on a laptop (v3 was trained with the Colab
   notebook `notebooks/colab_full_run.ipynb`, which does the same). It writes `models/<new>/` and
   `results/phase4/<new>/candidate_metrics.json`, and compares the new model with production on the same test incidents.
   `<new>` has to be a new name, such as the next number: the folder of a model that exists would be overwritten.
   `--production` has to be the current production model's folder, or the first check below fails.
3. Read `candidate_metrics.json`: `gates` must all be true before shipping it. Keep at most three model folders in
   the repo (production, candidate, previous; up to 64 MB each); delete older ones in the same commit.
4. Two rules in `worker.py` go by the model's chance of a real attack: from `ASK_FROM` on a person is asked, and from `SURE` on
   an earlier approval counts. Check that both limits still hold: `python -m scripts.unsure --models models/<new> --out new1.json`
   and `python -m scripts.same_action --model models/<new> --app <address of the demo> --out new2.json`, about half an hour each.
5. Commit `models/<new>/` and `results/phase4/<new>/`, push. After the deploy, the status line shows `Shadow: <new>`.

## 2. Shadow run
- The worker scores every new incident with the candidate too; the candidate never routes, closes or audits
  anything. The Model page shows agreement, routes that would change and accuracy on people's labels (GUIDE incidents only).
- The promotion check needs 200 shadowed live incidents. On the Space the replay stops at `REPLAY_LIMIT`
  incidents: raise it by at least 200 (Space settings, Variables, for example 200 -> 400). The replay goes on with the
  new ones, one every 20 s at the default speed (67 min for 200). Crew-routed incidents use the Gemini free quota (see `llm-quota.md`).
- `Shadow: off (could not load candidate ...)` on the status line: the candidate failed to load or its golden check.
  It is not retried and cannot collect shadow incidents; fix it and ship it as a new version.

## 3. Promote
1. Model page: "Changing the model" lists four checks, all read on the server from the candidate's
   own folder and the shadow table:
   - test macro-F1 not below production's, measured on the same test incidents against the current production;
   - the router auto-closes at most 1% of real attacks at 95% confidence (Clopper-Pearson upper bound);
   - golden scores and version lock present;
   - at least 200 live incidents shadow-scored.
2. `Promote <new>`, then confirm. It is refused unless every check passes, and only for the candidate that was on
   screen. The audit trail records `model_promoted` under `model:<version>` with who and the checks. Older
   candidates are marked `superseded` (they were compared with the old production); delete their folders.
3. Within 30 s the status line shows `Model: <new>`. Restarted workers load it too (the registry is in Postgres).

## 4. Roll back
1. Model page: `Go back to <previous>` names the model production replaced last. Click it, then confirm.
2. The model rolled back from is marked `rolled_back`: it is never restored, shadowed or promoted again. A fixed
   model ships as a new version (step 1).
3. Within 30 s the status line shows the restored version; `model_rolled_back` is in the audit trail.
4. If the status line says `Worker: failed` (a worker that could not load the production model at start has no
   model to keep), it starts on the restored one at its next try, within 10 minutes. Restarting the Space (Space
   settings, Restart) is only faster.
5. Refused with "folder ... is not on this server": that release no longer ships the older model. Redeploy a commit
   that has its folder, or promote a new candidate.

**Code rollback and models:** before rolling back a release (`rollback.md`), check that the older commit still has
the production model's folder under `models/`. If not, roll the model back first (section 4), otherwise the worker
cannot load production at start and stops.

**Alert `ModelLoadFailed`:** the production model failed to load for 5 minutes, so cases cannot be scored. First: read the error on the status line; if a promotion caused it, roll back (section 4), else check that the model's folder is in the release.

**Alert `Drift`:** the incident data has differed from the production model's training data for 2 hours (drift level 2). First: open the Model page to see which features moved, then consider a retrain (section 1); nothing breaks by itself.
