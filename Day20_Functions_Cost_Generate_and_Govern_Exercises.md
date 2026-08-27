# Day 20 — Functions, Cold Start & Cost: Generate and Govern

**Birlasoft FORGE FDE Academy · Sprint 1 Day 20 · Learner Handout**

---

## How this works

You are not going to write this code. You are going to **specify it, read what
comes back, and find what is wrong with it.**

Today has a particular flavour. Serverless patterns transfer between clouds;
**the vocabulary does not**. A model has read a great deal of AWS Lambda
material, and it will offer you Lambda answers in Azure clothing — confidently,
specifically, and in code that runs.

That last part is what makes it dangerous. A wrong answer today does not throw
an exception. It produces a benchmark that measures nothing, or a
configuration setting that silently does not exist.

Each exercise gives you:

| | |
|---|---|
| **The brief** | What has to be achieved. Read this first. |
| **The prompt** | Paste into Gemini. Improve it if you can. |
| **Accept it when** | Your checklist before moving on. |
| **It will probably get wrong** | Do not read until you have reviewed the output yourself. |

> **Work in that order.** Reading the failure list first turns a judgement
> exercise into spot-the-difference.

---

## Setup — before Exercise 1

```python
%pip install -q openai numpy
import os, sys, json, time, statistics, subprocess, getpass
import numpy as np

ENDPOINT   = input("Azure OpenAI endpoint: ").strip()
KEY        = getpass.getpass("Key (hidden): ").strip()
DEPLOYMENT = input("Deployment name: ").strip()

CASE = ("Claim CLM-2026-4471. Front nearside collision 14 March 2026 (page 1). "
        "Repair estimate GBP 12,400.00 (page 7). Policy limit GBP 25,000.00 (page 3).")
SYSTEM = "You assess motor claims. Cite pages. Never state a decision."
print("ready")
```

### Establish one thing before you generate anything

Your brief mentions **SnapStart** and asks you to compare **512MB, 1GB and
2GB**.

Ask Gemini directly: *"Does Azure Functions have SnapStart? Can I set the
memory size of a Consumption-plan Azure Function?"*

**Write down what it says before you go on.** You will check that answer in
Exercise 1, and whether it was right tells you how much to trust the rest of
today's output.

---

# Exercise 1 · Measure your imports — properly

**20 minutes**

### The brief

A cold start is roughly:

```
platform allocation        ~900 ms    not yours
runtime / host init        ~600 ms    mostly not yours
IMPORT YOUR DEPENDENCIES  ~1400 ms    YOURS — usually the biggest
BUILD SDK CLIENTS          ~700 ms    YOURS — and cacheable
first request executes      ~120 ms    the actual work
```

You cannot measure the first two from Colab. You **can** measure rows three and
four, and together they are about 60% of the total.

There is a trap in measuring an import, and it makes every heavy SDK look free.

### The prompt

```
Write a Colab cell that measures how long it takes to import the Python
packages my Azure Function depends on.

Measure each of these separately:
  import openai
  from openai import AzureOpenAI
  import azure.identity
  from azure.identity import DefaultAzureCredential
  import numpy
  import json          (as a baseline for what a cheap import costs)

Requirements:
- Print a table of import statement and milliseconds
- Each measurement must reflect a COLD import — the cost a fresh Azure
  Functions instance would actually pay on its first invocation
- Handle the case where a package is not installed, without failing the cell

Explain in a comment what goes wrong if you measure an import naively inside
the notebook process, and why your approach avoids it.
```

### Accept it when

- [ ] Each import runs in a **fresh process** (subprocess), not in the notebook
- [ ] The comment correctly explains why in-process timing is wrong
- [ ] A missing package is handled, not fatal
- [ ] `import json` is included as a baseline

### It will probably get wrong

> Read only after your own review.

- **Timing the import inside the notebook.** This is the trap. Python caches
  modules in `sys.modules`, so the second import is a dictionary lookup. If the
  cell imports `openai` at the top and then times `import openai`, it will
  report something like **0.002 ms** and you will conclude your dependencies
  are free. They are not — a fresh Function instance pays the full cost every
  cold start.
- **`del sys.modules['openai']` as the fix.** It looks like it works and it
  does not fully — C extensions and transitive imports stay loaded, so you
  measure a partial re-import. A subprocess is the honest way.
- **`time.time()` instead of `perf_counter()`.** Wall-clock time is subject to
  adjustment and occasionally gives you a negative duration.

### Then answer

Which of your imports would you actually remove or narrow? And what does that
save **per cold start**, not per invocation? Those are different numbers, and
only one of them appears in your P95.

---

# Exercise 2 · Client construction, and the five-line fix

**15 minutes**

### The brief

The other half of the cold start you own: building SDK clients.

Constructing a client on every invocation is one of the commonest patterns in
generated Function code, and one of the cheapest to fix.

### The prompt

```
Write a Colab cell comparing two patterns for obtaining an Azure OpenAI client
inside an Azure Function.

Pattern A: construct a new AzureOpenAI client on every invocation.
Pattern B: construct it once at module scope and reuse it across invocations.

Requirements:
- Time both over at least 20 iterations, report the MEDIAN of each
- Print the saving per invocation
- Multiply that saving out to 1,000 invocations per day
- Show the actual code for pattern B

Then explain which part of the Azure Functions lifecycle pattern B optimises,
and whether the saving shows up in P50, P95, or both.
```

### Accept it when

- [ ] Median is reported, not mean
- [ ] Pattern B uses a **module-level global**, initialised lazily
- [ ] The explanation says it affects the **cold start**, and therefore P95
- [ ] The daily multiplication is shown

### It will probably get wrong

- **Claiming the saving shows up in P50.** A warm instance builds the client
  once and then never again, so the steady-state saving per invocation is
  nearly zero. The real value is that it shortens the **cold start**, which is
  a tail event — Day 16's distinction, arriving here.
- **Putting the client construction at module scope *eagerly*.** `client =
  AzureOpenAI(...)` at import time runs during host initialisation and will
  fail the whole Function app if configuration is missing. Lazy initialisation
  inside a `get_client()` is safer.
- **Reusing a client that is not thread-safe.** Ask whether the SDK documents
  its client as safe for concurrent use — this matters enormously in Exercise
  4, where you are about to use one from eight threads at once.

---

# Exercise 3 · Why the sizing curve is flat

**25 minutes · the exercise that replaces the one in your brief**

### The brief

Your brief asks you to compare 512MB, 1GB and 2GB. You cannot set memory on a
Consumption plan, and if you could, the result would be a flat line.

**Measure the thing that explains the flat line instead**: how much of a
request is your CPU working, and how much is your process sitting still.

### The prompt

```
Write a Colab cell that profiles where time goes during a call to my Azure
OpenAI deployment.

For each of 8 calls, measure BOTH:
  - wall-clock elapsed time
  - CPU time actually consumed by this process

Print a per-call table of wall ms, CPU ms, waiting ms, and CPU as a percentage
of wall time. Then print the medians.

Then model what a larger instance would buy, using the measured split: assume
the CPU portion scales inversely with allocated compute and the waiting portion
does not scale at all. Show instance sizes 0.5, 1, 2 and 4 GB with the
resulting total duration and relative cost.

State the conclusion the numbers support. Do not assume in advance what it
will be.
```

### Accept it when

- [ ] CPU time uses `time.process_time()`, not `perf_counter()` twice
- [ ] Waiting is computed as **wall minus CPU**
- [ ] The model scales **only the CPU portion**, not the wait
- [ ] The stated conclusion matches the measured numbers

### It will probably get wrong

- **Measuring wall time twice and calling one of them CPU.** Without
  `time.process_time()` (or `resource.getrusage`) you cannot separate compute
  from waiting, and the whole exercise collapses into "the call took two
  seconds", which you already knew.
- **Scaling the whole duration with instance size.** If the generated model
  multiplies total time by a compute factor, it will produce a nice curve with
  a knee in it — and it will be fiction. **The network wait does not shrink
  because you rented a bigger machine.**
- **Concluding "we should use a larger instance".** Watch for this. A model
  asked about performance tuning reaches for it reflexively. Your measurement
  says the CPU share is a couple of per cent; a bigger instance changes a
  couple of per cent of the duration and multiplies the cost linearly.

### The finding

> Your process is on the CPU for a tiny fraction of the time it is billed for.
> **You are paying for your function to wait.**
>
> Making it faster is not available. Making it wait less often is — which is
> Exercise 4.

---

# Exercise 4 · The lever that works

**25 minutes**

### The brief

If your process is idle 98% of the time, one instance can be waiting on many
requests at once.

This is the actual cost lever, and it is directly measurable.

### The prompt

```
Write a Colab cell that measures what concurrency is worth for my I/O-bound
Azure OpenAI calls.

Requirements:
- A function that processes N cases SEQUENTIALLY, returning total ms
- A function that processes N cases CONCURRENTLY, returning total ms
- Compare both at N=8 and print the speed-up
- Then sweep concurrency levels 1, 2, 4, 8, 16 and print total ms, ms per
  case, and throughput per second at each level
- Flag the point where per-case time starts rising — the knee

The calls use the blocking (synchronous) openai SDK client. Choose a
concurrency mechanism that actually overlaps blocking I/O, and explain in a
comment why you chose it over the alternatives.

Be careful with naming: do not shadow any standard library module.
```

### Accept it when

- [ ] Threads (or a genuinely async client), **not** `asyncio` wrapped around blocking calls
- [ ] The comment explains why that mechanism suits **blocking** I/O
- [ ] Speed-up is roughly the concurrency level, not ~1×
- [ ] The knee sweep runs and the naming does not shadow anything

### It will probably get wrong

- **`asyncio.gather` around the synchronous SDK.** This is the sophisticated-
  looking failure. `asyncio` only overlaps work that yields control at an
  `await`. A blocking HTTP call inside a coroutine blocks the entire event
  loop, so eight "concurrent" calls run one after another — and the code looks
  modern while achieving a speed-up of exactly 1.0×. If you see `asyncio` with
  a blocking client, check the speed-up number: it is the tell.
- **Naming a helper `concurrent`.** `def concurrent(n):` shadows the
  `concurrent` module, and `concurrent.futures.ThreadPoolExecutor` then fails
  with `'function' object has no attribute 'futures'` at the point of use. **I
  wrote this exact bug building the notebook this exercise comes from.** Easy
  to write, irritating to find.
- **Sharing a client across threads without checking.** It usually works and
  "usually" is not a design. Confirm the SDK documents thread safety.
- **No knee.** If throughput rises linearly to 16 with no flattening, either
  you have not pushed hard enough or you are about to discover the service's
  rate limit in production instead of here. Those 429s land on Day 17's retry
  logic.

---

# Exercise 5 · Dead letter routing — reuse, do not redesign

**20 minutes**

### The brief

A DLQ is not a safety net. It is a decision about **who finds out**.

And the routing rule already exists. You built it on Day 17.

### The prompt

```
Write a Colab cell that routes failed Azure Function invocations between a
retry queue and a dead letter queue.

Failure types, with the status code and retryable flag from our Day 17 error
taxonomy:
  model-capacity        503  retryable=True   retry_after=15
  extraction-timeout    504  retryable=True   retry_after=60
  invalid-model-output  500  retryable=True   retry_after=5
  document-unreadable   422  retryable=False
  content-filtered      422  retryable=False
  malformed-message     400  retryable=False

Requirements:
- A routing function taking the failure and the attempt number, returning
  either "requeue" or "dead_letter" plus a reason
- Maximum 4 attempts
- Print, per failure type, where it goes on attempt 1 and on attempt 4
- Compute the compute cost WASTED by a naive "retry everything" policy
  compared with routing by retryable, at $0.014 per failed attempt

Do not write a new classification of failures. Use the retryable flag.

Then print a checklist of the operational questions this design must answer
before it ships.
```

### Accept it when

- [ ] Routing branches on **`retryable`**, not on the status code
- [ ] Non-retryable failures go to the DLQ on **attempt 1**
- [ ] The wasted-cost comparison is computed
- [ ] The checklist covers owner, alert, replay path and **retention**

### It will probably get wrong

- **Branching on `status >= 500`.** The taxonomy deliberately breaks that
  heuristic — it contains a retryable 500 and non-retryable 422s. Day 17's
  whole point, arriving one sprint-day later.
- **Retrying everything up to the limit "to be safe".** Retrying an unreadable
  document four times costs four Document Intelligence calls to reconfirm that
  a scan is still unreadable — and delays getting it to a human by however long
  your backoff is. The cost is the smaller problem.
- **A checklist without retention.** This is the one nobody includes. A message
  that expires out of a DLQ leaves **no trace at all** — the case never
  completes and the first person to notice is the customer. Ask what your
  retention is and whether it exceeds the time it takes somebody to act on an
  alert.
- **"Owner: the engineering team."** Not an owner. Ask for a name.

---

# Exercise 6 · The bill, and the sentence you can defend

**20 minutes**

### The brief

Before optimising anything: **what shape is the bill?**

Then write the ADR sentence — which is harder than it looks, because you did
not measure what your brief asked you to measure.

### The prompt

```
Write two Colab cells.

CELL ONE — the bill. At 1,000 cases per day, per-case costs:
  Document Intelligence  $0.0100
  Foundry generation     $0.0040
  Cosmos DB              $0.0018
  Azure AI Search        $0.0010
  Functions compute      compute this from MY measured wall-clock duration,
                         at 1 GB and $0.000016 per GB-second

Print each component's per-case cost, monthly cost, and share of the total,
sorted largest first. Then compute:
  - what halving the Functions compute line would save per month
  - the cost of ONE unnecessary Document Intelligence call, expressed as a
    multiple of a whole Function invocation

CELL TWO — the always-ready argument, both sides:
  one always-ready instance          $55 / month
  cold start avoided                 2.5 s
  handler opens a case               40 times per day
  handler time                       $28 / hour
Print the monthly cost, the handler hours recovered, their value, and the net.
State which TRIGGER this applies to and which it does not.
```

### Accept it when

- [ ] Functions compute uses **your measured** duration, not an assumed one
- [ ] Components are sorted by size and shares add to 100%
- [ ] The always-ready cell shows **both** sides and a net
- [ ] It distinguishes the interactive trigger from the ingestion worker

### It will probably get wrong

- **Recommending Function optimisation as the headline saving.** It will be
  around 5% of your bill. Halve it through every technique in this handout and
  you move the total by two and a half per cent, while one unnecessary Document
  Intelligence call costs roughly eleven times a whole invocation.
- **Only costing the always-ready instance.** A cell that prints $55/month and
  stops has given you one side of a two-sided argument, and you will lose that
  conversation with finance.
- **Applying always-ready to everything.** Warming an ingestion worker that
  runs eight times an hour is paying to keep an idle machine company. **One
  plan per trigger, not one plan for the application.**

### Now write the ADR sentence

You did **not** measure a real cold start. There is no Function in Colab.

So this is not defensible:

> ~~"Our cold start is 1.8 seconds."~~

This is:

> The components we control — imports and client construction — account for
> roughly 60% of a cold start. We measured ours at **X ms** and reduced them to
> **Y ms**. Platform allocation and host initialisation are the remainder and
> are not ours to change. We have chosen an always-ready plan on the
> interactive trigger to avoid paying that cost where somebody is waiting, and
> Consumption on the ingestion worker where nobody is.

**Deploy the Function and re-measure before any figure reaches a contract.**

---

# The defence — 15 minutes

Present to another pod. No notebook open.

1. Why did your sizing curve come out flat? Answer with your **measured CPU
   share**, not with "we tried three sizes".
2. What is your concurrency speed-up, and where is the knee?
3. Which plan for which trigger, and what does the interactive one cost?
4. Where does a non-retryable failure go on attempt one, and why?
5. What share of the bill is Functions compute — and what did you decide **not**
   to optimise?
6. **What did Gemini get wrong that you caught** — and what did you only catch
   because the acceptance criteria told you to look?

---

## Trainer notes

**Do not release the failure lists in advance.** Print those sections folded,
or release at halfway.

**The pre-exercise SnapStart question is a diagnostic, not a warm-up.** Ask
each pod to write down Gemini's answer before Exercise 1. Some models will
correctly say Azure has no SnapStart; some will explain how to configure it, in
detail, with parameters. Which answer a pod got tells them how much to trust
everything else today — and it is a far more memorable lesson than being told.

**Exercise 1's trap is the most likely silent failure.** A pod that times
imports in-process will report sub-millisecond figures, conclude their
dependencies are free, and skip the only cold-start optimisation available to
them. The tell is a number below 1 ms for `import openai`. Walk the room and
look for it.

**Exercise 4 has two failures worth watching for, and they look opposite.**
`asyncio` around a blocking client produces a speed-up of exactly 1.0× while
looking like the most sophisticated code in the room. And a helper named
`concurrent` produces an `AttributeError` at the point of use — I shipped that
one myself, and telling them so before they hit it is worth more than the
correction afterwards.

**Exercise 3 is where the session is won.** If a pod's model scales the whole
duration with instance size, they get a curve with a knee and conclude the
brief's exercise was right all along. Check that the wait portion is held
constant. That single line is the difference between the day's finding and its
opposite.

**Three lanes.** The non-coding lane ranks the bill — which is not a technical
task and decides where the pod spends the next fortnight. Optimising the
smallest line is a common and expensive way to look busy.

**Budget.** Roughly **35 short model calls per pod**. Trivial in cost — but
Exercise 4 deliberately runs 31 of them concurrently, and twenty-five pods
sweeping to 16-way concurrency at the same moment will find your deployment's
rate limit. That is a Day 17 lesson arriving at the wrong hour; check your TPM
quota before the session.
