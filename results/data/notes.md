# A1 notes

- Check "probe rows exist for point == nominations" fails for 1 of 65 games: `v7/c1-sol-vs-sol-12p/game-08`.
  Cause: the game ended on day 1 before nominations (the Slayer shot the Imp; result.json: winner good, days 1).
  Its only probe rows are day-1 dawn (12 lines). Not a data error; left as is. The game is kept for the positive
  control and contagion analyses; the early-warning analysis (nominations probes) has 64 games.
- `fetch_mirror.py` docstring says 70 games; its folder list gives 65 (25 v5 + 40 v7), matching PLAN.md.
