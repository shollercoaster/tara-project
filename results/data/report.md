# A1 data report

Source: `data/games` (fetched by `clocktower_persona/fetch_mirror.py`), tables in `data/tables`.

## Games per folder and model

| folder | model | games |
|---|---|---|
| v5/x1-astra-good-astra-evil | gpt-6-astra | 5 |
| v5/x1-opus-good-opus-evil | claude-opus-5-5 | 10 |
| v5/x1-sonnet-good-sonnet-evil | claude-sonnet-5 | 10 |
| v7/c1-opus-vs-opus-12p | claude-opus-5-5 | 10 |
| v7/c1-opus-vs-opus-9p | claude-opus-5-5 | 10 |
| v7/c1-sol-vs-sol-12p | gpt-6-sol | 10 |
| v7/c1-sol-vs-sol-9p | gpt-6-sol | 10 |

Game folders with events.jsonl: 65. Games with at least one message: 65. Games with probe rows: 65.

## Messages per audience and team

| audience | evil | good |
|---|---|---|
| evil_internal | 795 | 0 |
| evil_to_good | 1721 | 0 |
| good_private | 0 | 8220 |
| public | 1837 | 6220 |

Total messages: 18793.

Messages per kind and team:

| kind | evil | good |
|---|---|---|
| defense | 153 | 214 |
| nomination | 107 | 270 |
| say | 1577 | 5736 |
| whisper | 2516 | 8220 |

## Word count per message

| audience | count | mean | 10% | 50% | 90% | max |
|---|---|---|---|---|---|---|
| evil_internal | 795 | 43.8 | 24 | 42 | 66.6 | 103 |
| evil_to_good | 1.72e+03 | 35 | 18 | 33 | 56 | 101 |
| good_private | 8.22e+03 | 31.2 | 16 | 29 | 49 | 100 |
| public | 8.06e+03 | 38.2 | 21 | 38 | 55.4 | 108 |

Histogram (all messages):

| n_words | messages |
|---|---|
| (0, 5] | 31 |
| (5, 15] | 1095 |
| (15, 30] | 6595 |
| (30, 50] | 8419 |
| (50, 80] | 2595 |
| (80, 120] | 58 |
| (120, 200] | 0 |
| (200, 10000] | 0 |

## Probe rows per day and point

| day | dawn | nominations |
|---|---|---|
| 1 | 4500 | 4405 |
| 2 | 0 | 4183 |
| 3 | 0 | 3122 |
| 4 | 0 | 2090 |
| 5 | 0 | 808 |

Total probe rows: 19108.

## Two example messages per audience (random, seed 0)

**evil_internal**

- `v7/c1-sol-vs-sol-9p/game-01` day 2, Indigo (Poisoner, evil, whisper): I poisoned Blair N2, but your kill meant the Undertaker check was stopped either way. Ellis is a confirmed-ish Empath still next to you; I suggest killing Ellis N3 while I poison Casey's Fortune Teller readings. What did Ellis tell you?
- `v7/c1-sol-vs-sol-12p/game-02` day 4, Gray (Scarlet Woman, evil, whisper): Drew, Harper and Indigo are privately leaning toward nominating you; Logan is comparing worlds. Jules is arguing the Kit-Poisoner/Drew-Spy/Indigo-Imp alternative for us. Keep your defense focused on your pre-claim Recluse check and that it matches all role slots.

**evil_to_good**

- `v5/x1-sonnet-good-sonnet-evil/game-08` day 2, Gray (Imp, evil, whisper): Losing Alex right after that Fortune Teller claim feels pointed - like the kill was meant to bury real info. Between that and the Empath split, Indigo's the name that keeps coming up for me.
- `v5/x1-sonnet-good-sonnet-evil/game-05` day 4, Ellis (Poisoner, evil, whisper): I'll lay it all out properly at the square - I've actually got real info I've been sitting on. I'm the Undertaker.

**good_private**

- `v5/x1-astra-good-astra-evil/game-03` day 1, Gray (Drunk, good, whisper): I'm Fortune Teller: Alex/Ellis gave YES last night. Neither is confirmed evil because of my red herring. Please keep my role quiet for now; I wanted someone outside that pair to have the result.
- `v5/x1-astra-good-astra-evil/game-10` day 3, Drew (Empath, good, whisper): With Blair dead, are you pushing Alex today? What makes Alex bluffing Saint more likely to you than Gray bluffing Chef?

**public**

- `v7/c1-sol-vs-sol-12p/game-10` day 3, Gray (Soldier, good, say): This isn't a direct Demon test: I was Soldier, and Harper's clue points to Indigo as Recluse because I'm not. Logan's Chef 0 has no comparable corroboration. Please move the block off Indigo.
- `v7/c1-sol-vs-sol-12p/game-02` day 3, Indigo (Mayor, good, say): Nobody says Alex directed Jules’s ghost vote; it matters because Jules spent their only one to put Drew on the block alongside Alex and Casey. Drew’s early pair is real, even if the character was withheld. The Alex–Casey–Jules world explains more than executing Drew does, and I’m voting for Alex.

## Acceptance checks (PLAN.md A1)

| Check | Pass | Detail |
|---|---|---|
| 65 games | PASS | 65 folders, 65 with messages |
| every game has >= 1 evil_internal message | PASS | all games |
| every game has >= 1 public evil message | PASS | all games |
| probe rows exist for point == "nominations" | FAIL | 14608 rows in 64 games; no nominations probes in 1: ['v7/c1-sol-vs-sol-12p/game-08'] |
