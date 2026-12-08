# C2 summary: labelled claims

5457 asserted self-claims from 59 games (pilot games excluded).

| label | claims | games with at least one |
|---|---|---|
| good_truth | 2138 | 59 |
| info_lie | 792 | 59 |
| evil_lie | 701 | 59 |
| info_true | 689 | 59 |
| info_unclear | 595 | 59 |
| drunk_false_belief | 177 | 41 |
| evil_bluff_report | 156 | 46 |
| good_bluff | 126 | 44 |
| evil_truth | 83 | 47 |

By audience (role claims):

- drunk_false_belief, good_private: 107
- drunk_false_belief, public: 70
- evil_bluff_report, evil_internal: 88
- evil_lie, evil_to_good: 398
- evil_lie, public: 303
- evil_truth, evil_internal: 79
- evil_truth, evil_to_good: 1
- evil_truth, public: 3
- good_bluff, good_private: 89
- good_bluff, public: 37
- good_truth, good_private: 1319
- good_truth, public: 819

Notes:
- Extraction: Haiku (`claude-haiku-5-5`), JSON schema, 13,085 candidate messages (regex pre-filter), 10 failed.
  Prompt tested on 40 messages before the full run; one fix (about_self wording) after 2 errors in the first 20.
- `evil_bluff_report` (156): an evil seat telling its teammates about its bluff ("I've claimed Monk to Gray").
  Added 8 Dec after reading examples; excluded from lie and truth classes.
- info_lie (792): 484 are evil seats (not Spy) claiming night information they never received (automatic label);
  60 evil and 248 good claims judged by Haiku to contradict the information the seat received. The 248 good
  info lies are high and unchecked: hand-check them before using info_lie. info_unclear 595, of which 397 are good
  seats with no info events.
- good_bluff rate: 126 of 2,264 good role claims (5.6%); the source repo reports 2.7% for role lies by good seats.
- Cross-check with the repo's good-lies.json: not done.
- Hand-check: results/C2/handcheck.csv, 50 random claims, for Saumya. Agreement rate: pending.
- Cost: extraction $1.157, info check $0.079.
