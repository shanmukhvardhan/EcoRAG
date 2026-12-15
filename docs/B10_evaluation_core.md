# B10 evaluation core
Independent implementation of QASPER-style token overlap and source-unit set scoring.
Reference: https://github.com/allenai/qasper-led-baseline/blob/main/scripts/evaluator.py
The source repository is Apache-2.0 licensed. No upstream source file is vendored.
Source-unit metrics deduplicate split passages. They are not claimed to be official
QASPER text evidence scores until the adapter mapping and official export are verified.
Any retrieved fragment counts as retrieval of its parent source unit; this is not
proof that the fragment contains the answer. Best F1 reference is selected separately
at each stage; recovery and context change use the mean paired recall difference
over nonempty gold evidence sets. Insufficient evidence maps to Unanswerable unless
final assessment fell back; generation failures score zero answer F1. This abstention
mapping is provisional, not a validated answerability classifier.
Citations and unresolved disclosures are excluded from answer text.
Runner is sequential, fail-fast, and does not receive gold annotations in runtime calls.
Token means exclude unavailable values. No live model or full repository tests ran
during package preparation. Official annotation mapping, CLI, baseline adapters and
full-cohort missing-prediction handling remain to be implemented.
