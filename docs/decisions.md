# Why it is built this way

The choices that shaped the project, what else was considered, and what each one costs.

### 1. A model grades, agents explain
Asking an LLM to grade every incident would be slow and costly, and it was worse here. In earlier trials the agents could overrule
the model, and they broke more correct grades than they fixed (7 against 3 in the first trial, 5 against 2 in the second:
`results/phase2/crew_eval_run1.json`, `crew_eval_run2.json`). Now they keep the model's grade and send a confident disagreement
to a person. **Cost:** the agents cannot fix the model's mistakes by themselves.

Organisations the model has never seen looked like the exception: the agents found 34 of 59 attacks there, v3 only 7. Should a person
be asked whenever only the agents see an attack? The rule was set before the test: a third of these cases have to be real attacks. It
was 22%, and next to v4, which learned to do without an organisation's history, it is 11%, not clearly better than picking cases at
random ([results.md](results.md#agent-crew-and-guardrails)). So the answer was a better model (number 8), not a say for the agents.

At organisations with a history the agents did better: among the live demo's first alerts they saw about half of the attacks that v3
misses, and took few harmless incidents for attacks. But they mostly read it off one lookup. The plain rule "the most similar earlier
incident was an attack" sees two thirds of them, without an LLM and without a false alarm there. So the app follows that rule (number
10), and the agents still have no say.

### 2. The threshold for closing incidents is calculated
A fixed cut-off such as 5% was the first idea. Instead it is calculated on validation data so that at most 1% of real attacks are
closed, with 95% confidence. An earlier version without that safety margin went over the limit on the test data.
An incident with several detectors is closed only if each detector's alerts, scored alone, would be closed too: otherwise a few
noisy alerts hide a real attack ([results.md](results.md#next-model-and-drift)).
**Cost:** fewer incidents are closed, and the limit can still be exceeded, on unusual stretches of traffic and on days later than the
training data.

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

### 8. A new customer teaches the model with a few grades
The model leans on how past incidents of the organisation and of the detector were graded, and a new customer has no such history.
Training a model for each customer was the first idea. Instead the trained model stays as it is, and only this history is
replaced, by what the customer's own people graded. Five grades already help a lot, no training run is needed, and nobody's grades
affect another customer ([model card](model-card.md#results)). The app picks the incidents to grade at random, because from
harmless ones alone the model learns to overlook attacks. The threshold for closing incidents does not keep its limit there, so the
agents look at every uploaded incident. **Cost:** more LLM calls, and people have to grade before the model is of much use.

From v4 on, training prepares the model for this. Nearly all training incidents come with a long history, so v3 never learned to do
without one. v4 also sees light copies of them, encoded as if their organisation had graded none, 5, 20 or 50 incidents so far. A
second model only for new customers did about as well in tests, but one model is simpler to ship, check and roll back. **Cost:** the
copies must not count too much: at full weight the model did worse at the organisations it knows.

A file can also bring the grades that the team gave before, such as the classifications in Microsoft Defender. Those count at
once, and the agents skip these incidents. Such grades can be one-sided. Ignoring files without a single attack was tried: it
found hardly more attacks and made the grades much worse, as many organisations really have none among their first 50 incidents.
So the app uses them all, and warns whoever sends harmless ones only.

From 20 grades on, the upload page also says how far the customer can trust the model. It grades each graded incident again as if
only the others were known, and the page compares that with the team's grade. This costs no LLM call. The first idea was to show
only how often the two agree. That would have misled: with hardly any attack among the grades, 9 in 10 of the model's later grades
are still right, but it overlooks nearly every attack ([numbers](model-card.md#results)). So the page counts attacks apart, and next
to each result it says what such a result was worth at the organisations of the test. **Cost:** the graded incidents are scored once
more, and somebody who grades only the model's mistakes sees it worse than it is.

### 9. Half of the spot-checks go where the model was least sure
People check 2% of the cases that closed without them. Picked at random, these checks show how much slips through, but they catch
little of it: 61 of 3,086 attacks in the test data. With half of them spent on the cases the model was least sure about, the same
work catches 418 ([results.md](results.md#next-model-and-drift)). The random half stays, because only that finds mistakes the
model is sure of.
An attack that people find also brings back the closed cases that share an alert with it. The first idea was the other way round:
to copy the grade to every later incident with the same alert. But the next one usually comes within hours, before anybody has
graded the first. **Cost:** with fewer random checks, the estimate of what slips through is less exact.

### 10. A person sees what looks like an earlier attack
In the live demo some real attacks closed as harmless although the agents had written that the most similar earlier incidents were
attacks: a case keeps the model's grade. Now such a case goes to a person, after the agents have looked at it. The incidents have to
share at least two identifiers, such as an account and a device, because one alone can be an address that everybody uses. Copying the
earlier grade instead would be wrong about every second time ([results.md](results.md#next-model-and-drift)). It works for a new
customer too, from the first incidents they grade. **Cost:** people look at 1 to 2% more incidents, and it only finds attacks that
resemble one that people have graded before.

Often the similar case has closed before anybody grades the attack. So when people find an attack, the closed cases for which it is
the most similar earlier incident come back to them. The first idea was to compare with graded incidents only, as above. Tested
where people grade only what reaches them, that brought back about twice as many cases, but not many more attacks, and sometimes
dozens of cases after one answer. So every earlier incident counts here: if the most similar one has closed too, the case stays
closed until people find that one to be an attack. It also stays closed if it began more than a day after the last trace that both
share. Such cases were hardly ever attacks, in the first test days and in the last. After an attack that the model itself had missed
they more often are, but people find few of those, and most of what lifting the limit for them brought back was harmless. **Cost:**
up to half a percent more incidents for people. The gain is large only where people grade much of what comes in
([results.md](results.md#next-model-and-drift)).

### 11. A person is asked when the model is not sure
The likeliest of the three grades counts, so an incident with a 45% chance of an attack could close as harmless. Now a person sees it
from a chance of 30% on, after the agents have looked at it. A first look at all the test data had suggested that limit, but numbers
one has already seen prove little. So the way to choose it was fixed: the lowest one at which a third of these incidents are real
attacks, the same bar as in number 1. A model that knew only older days then tried it on three days in June, came to 30% as well,
and was tested on the days after them, where a third were attacks again ([results.md](results.md#next-model-and-drift)). Grading them
all as attacks would be wrong two times in three, so the model's grade stays. **Cost:** people look at about 4% more incidents, and
most are harmless. About a third of them come from a single organisation.

### 12. One approval settles all cases that wait for the same action
An attack on one device often comes in as several incidents, and each of them asked for the same action. Now an approval counts for
all that wait for it at that moment and were on the page. A rejection counts only for its own case, because the reason may lie in
that incident. At first every later case asked again; number 14 says which ones no longer do. Every case still goes through the step
that counts approvals, so nothing runs with too few people, and the audit trail says on which case the approval was given. Nearly all
cases that were settled like this in a test were real attacks ([results.md](results.md#next-model-and-drift)). **Cost:** nobody reads
the other cases before they are settled, and a few of them are harmless.

### 13. One person can undo an approved action
For about one in nine devices, accounts and addresses that an action would hit, no case that asks for it is a real attack
([results.md](results.md#next-model-and-drift)). Some of those will be approved all the same, and then somebody cannot work. So one
person is enough to take an action back, even where two had to approve it: anybody who may decide on the case. The undo counts in
every case in which the action stands, since a device cannot be free in one case and isolated in another. The case does not go back
to waiting: a person has just said no to that action, and the next case with that device asks again. It also stops counting as an
attack that people found, which would bring closed cases back (number 10), until somebody grades it as one. Who did it is written
down before anything changes. **Cost:** one person can free a device that two others had good reason to isolate. The history says who.

### 14. An approval also counts for new cases, for a week
The same attack often comes in again a day later and asks for the action that somebody has just approved. Such a case is now settled
at once. Nobody reads it first, so the limits are strict. At least 99 of 100 of these cases had to be real attacks in the test. My
first limit, a chance of 90%, passed it. But the model had learned from incidents of the same days. With models that knew only
earlier days, as in real use, up to 5 in 100 were harmless once the ten biggest organisations were left out. So the limits now have
to hold for such models too. Of all that I tried on half of the organisations, 7 days and a chance of at least 99% save the most
under that condition, and they held on the other half ([results.md](results.md#next-model-and-drift)). I also added two conditions
for safety. Every device and account in the new case must have been in the approved one, so that an attack that spreads still goes
to a person. And in an uploader's organisation the model's chance does not count, only a person's grade: the test had too few such
cases to be sure of 99 in 100. The time runs from the click, so that settled cases cannot keep an approval alive. An undo, or one
case with that action graded as harmless, ends it. **Cost:** this saves only about 2 or 3 decisions in 100 cases, and 90% would have
saved 5 to 7. A few of these cases are harmless and nobody notices at first. And whoever gives a cleaned device back has to undo the
action here too, or the next case isolates it again without a question. The data covers two weeks, so nobody knows how safe more than
7 days would be.
