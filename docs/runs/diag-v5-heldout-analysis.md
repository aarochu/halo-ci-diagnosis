# diag-v5 held-out analysis: what improved and what still fails

Generated with `python -m repair_training.eval_report` from the held-out evals in [diag-v5.md](diag-v5.md)
(13 cases from 5 repositories never trained on, 4 attempts each, same judge).

## Findings

1. **Training improved root-cause identification.** Among graded answers the judge found the right cause 33% of the
   time for the base model and 65% at checkpoint-50 (58% at 75, 54% at 100). Invalid or missing answers went from
   6% of episodes to none.
2. **Evidence is the bottleneck.** Evidence was accepted in 0% of graded answers for every model except
   checkpoint-75 (6%, its 3 passes). The judge's reasons say the cited lines show unrelated output (git progress,
   Maven footers, a module that compiled fine), not the error.
3. **The model cites the wrong part of the log, not slightly wrong line numbers.** In checkpoint-75 answers with the
   right cause but rejected evidence, only 4 of 28 log citations contain any error-like line
   (`error:`, `does not exist`, `cannot find symbol`, `BUILD FAILURE`, ...), and none of the other 24 is within 100
   lines of one. The agent finds the cause with `grep`, then cites a different chunk (typically the end of the log
   that `tail` printed) instead of the lines its grep returned.
4. **Some "wrong cause" verdicts are near misses**, e.g. the right constructor-arity error blamed on the other call
   site, or the right missing dependency with the cause hedged across several options.

Implications: reward evidence separately so the 0.5 answers have a gradient toward citing the error lines
(`DIAGNOSIS_RUBRIC=decomposed`), and make the prompt say to cite the lines the search printed, not the end of the log.

## Report

| Run | Cases x attempts | Mean reward | Pass | No answer | Unparseable | Invalid citation | Graded | Over-broad (of graded) | Right cause (of graded) | Evidence accepted (of graded) |
|---|---|---|---|---|---|---|---|---|---|---|
| base | 13 x 4 | 0.202 | 0% | 2% | 2% | 2% | 94% | 8% | 33% | 0% |
| ckpt25 | 13 x 4 | 0.267 | 0% | 0% | 0% | 0% | 100% | 10% | 49% | 0% |
| ckpt50 | 13 x 4 | 0.362 | 0% | 0% | 0% | 0% | 100% | 0% | 65% | 0% |
| ckpt75 | 13 x 4 | 0.360 | 6% | 0% | 0% | 0% | 100% | 0% | 58% | 6% |
| ckpt100 | 13 x 4 | 0.315 | 0% | 0% | 0% | 0% | 100% | 0% | 54% | 0% |

Paired against `base` (per-case mean reward):

| Run | Mean diff | Cases better / worse | Sign-flip p |
|---|---|---|---|
| ckpt25 | +0.065 | 6 / 4 of 13 | 0.144 |
| ckpt50 | +0.160 | 9 / 1 of 13 | 0.006 |
| ckpt75 | +0.158 | 8 / 2 of 13 | 0.017 |
| ckpt100 | +0.113 | 8 / 2 of 13 | 0.038 |

## Examples from `ckpt75`

### right cause, evidence not accepted (3 shown)
- **HubSpot-Baragon-82788285** (reward 0.50), cited log-failed-0a6fdce65a78.txt 5909-5938
  - answer: The Java compilation failed because the package `com.palominolabs.metrics.guice` does not exist, and the class `MetricsInstrumentationModule` is referenced but not found. This indicates that a required dependency or library is missing or not properly included in the build environment.
  - grading: judge anthropic/claude-haiku-5.5: root_cause_matches=True evidence_supports=False: The submission names the right missing dependency (the metrics-guice package providing MetricsInstrumentationModule), but the cited excerpts show BaragonCore compiling with 'Nothing to compile' and no compilation error, so they do not show the claimed failure.
- **HubSpot-Baragon-83756077** (reward 0.50), cited log-failed-6f956fddd479.txt 6650-6685, preceding_diff-failed-9510c47d65f1.txt 14-42
  - answer: The Java compilation failed because the constructor of the LockTimeoutException class was called with only one argument (a String), but it requires two arguments (a String and a ReentrantLock). In the preceding diff, the code changed from throwing a LockTimeoutException with only a message to thr...
  - grading: judge anthropic/claude-haiku-5.5: root_cause_matches=True evidence_supports=False: The submission correctly identifies the LockTimeoutException constructor arity mismatch (one-argument call versus a required String and ReentrantLock), matching the reference. However, the cited log excerpts are unrelated build output (git properties, npm warnings) and never show the compiler error, and the diff ...
- **HubSpot-Baragon-84971314** (reward 0.50), cited log-failed-26f0557dbe7c.txt 3225-3269
  - answer: The Java compilation failed because the method `createNode(java.lang.String)` does not exist in the class `com.hubspot.baragon.data.BaragonRequestDatastore`. This is a missing method reference in the source code, which likely results from a change in the API or a missing import.
  - grading: judge anthropic/claude-haiku-5.5: root_cause_matches=True evidence_supports=False: The submission correctly identifies the missing createNode(String) helper as the cause, but the excerpts only show generic Maven error footers and plugin setup lines and never show the compilation error or any reference to createNode.

### wrong cause (3 shown)
- **HubSpot-Baragon-82788285** (reward 0.10), cited log-failed-0a6fdce65a78.txt 5909-5938
  - answer: The Maven compilation failed because the package `com.palominolabs.metrics.guice` does not exist, leading to a missing class error for `MetricsInstrumentationModule`. This indicates a dependency issue where the required library or module is either missing from the project's dependencies or not pr...
  - grading: judge anthropic/claude-haiku-5.5: root_cause_matches=False evidence_supports=False: The submission hedges between a missing dependency, a version problem, and a package rename, and never names BaragonService's POM as the place the metrics-guice dependency is missing. The excerpts show BaragonCore compiling cleanly with no dependency problems and no 'package does not exist' error, so they do not...
- **HubSpot-Baragon-83337307** (reward 0.10), cited log-failed-ef1e07429a25.txt 104-115
  - answer: The Maven build failed due to a malformed POM file, specifically in the `pom.xml` file at line 115, column 3, where an unexpected '<' character is present in the markup. This character is interpreted as the start of a tag, but it appears to be incorrectly embedded within the XML content, causing ...
  - grading: judge anthropic/claude-haiku-5.5: root_cause_matches=False evidence_supports=False: The submission claims a malformed '<' in pom.xml at line 115, but the excerpts are only git 'Compressing objects' progress lines with no reference to pom.xml, merge-conflict markers, or any XML parse error; the reference cause (unresolved merge-conflict markers in BaragonData/pom.xml dependency declarations) is ...
- **HubSpot-Baragon-83756077** (reward 0.10), cited log-failed-6f956fddd479.txt 6650-6681, preceding_diff-failed-9510c47d65f1.txt 21-23
  - answer: The Java compilation failed because the constructor of `LockTimeoutException` in `com.hubspot.baragon.exceptions.LockTimeoutException` was called with only one argument (`java.lang.String`), but it requires two arguments (`java.lang.String` and `java.util.concurrent.locks.ReentrantLock`). This mi...
  - grading: judge anthropic/claude-haiku-5.5: root_cause_matches=False evidence_supports=False: The submission has the constructor arity mismatch right but blames the two-argument call (agentLock) in LifecycleHelper.java, while the reference says the one-argument call in ResyncListener is the broken one and passing agentLock is the fix. The excerpts are routine info log lines and the diff, with no compiler...

### refused before grading (0 shown)

### passed (2 shown)
- **HubSpot-Baragon-83756077** (reward 1.00), cited log-failed-6f956fddd479.txt 6650-6681, preceding_diff-failed-9510c47d65f1.txt 14-42
  - answer: The Java compiler error in the build is due to a mismatch in constructor arguments when instantiating the `LockTimeoutException` class. The code in `ResyncListener.java` calls the constructor with only a `String` argument, but the `LockTimeoutException` class requires two arguments: a `String` an...
  - grading: judge anthropic/claude-haiku-5.5: root_cause_matches=True evidence_supports=True: The submission identifies the same mechanism as the reference: a one-argument LockTimeoutException call that conflicts with the two-argument (String, ReentrantLock) constructor. The preceding diff shows the old one-argument throw and the new call passing agentLock, which supports that, though the compiler error it...
- **Nukkit-Nukkit-147959283** (reward 1.00), cited log-failed-64625607a7ac.txt 726-745, preceding_diff-failed-820913ec8b84.txt 15-158
  - answer: The Maven build failed due to an unreported exception in the Java source file EntityDamageEvent.java. Specifically, the method at line 67 in EntityDamageEvent.java throws an uncaught cn.nukkit.utils.EventException, which must either be caught or declared in the method signature. This issue was in...
  - grading: judge anthropic/claude-haiku-5.5: root_cause_matches=True evidence_supports=True: The submission identifies the same mechanism as the reference: EventException is a checked exception that is thrown without being caught or declared, and it attributes this to the build's unreported-exception error. The diff shows the change that made EventException extend Exception and added the throws, though th...
