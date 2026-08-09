# RoyalUr cheat-detection — progress notes

Goal: statistically detect cheaters on royalur.net (Royal Game of Ur), using
ELO-style rating plus the site's own per-game luck/accuracy analysis. This doc
is a handoff so work can continue in a new session/tool without losing context.

## Setup

- Project root: `royalur-cheat-detection/` (sibling dir to this repo's other
  projects). venv at `venv/`, deps in `requirements.txt`.
- API key lives in `.env` as `ROYALUR_API_KEY` (gitignored). Base URL
  `https://api.royalur.net/api/v1`, bearer auth, 600 req/min.
- `src/api_client.py` — thin wrapper (`RoyalUrClient`), handles 429 backoff.

## API quirks discovered (worth telling the dev, already did)

- The documented `season` query param on `GET /games` is **silently ignored**
  server-side — filtered and unfiltered calls return identical results
  (verified empirically). Use `mode=ranked&settings={finkel,blitz,masters3d}`
  instead, which works correctly. `src/fetch_data.py` already does this.
- `GET /games/{id}` has no example response in the dev docs; schema is
  `contents.states[]`, each entry `{turn: "L"|"D", type: "move"|"roll",
  roll: {dies: [4 floats -1..1], value: 0-4}, move?: {src?, dest}, time}`.
  `type: "roll"` with empty `moves` = forced pass (no legal move that turn).

## Data pipeline

- `src/fetch_data.py` — paginates `/games` via `before_game` cursor, caches
  raw JSON to `data/raw/ranked_{finkel,blitz,masters3d}.jsonl`. Run with no
  `--max-games` arg for full history (default is now unlimited/paginate-to-
  exhaustion; only cap it if you want a fast partial pull).
- `src/build_dataset.py` — flattens raw JSON into `data/games.parquet`, one
  row per player-side-per-game (so each game = 2 rows). Key columns:
  `mean_roll_delta` (luck), `mean_move_delta` (accuracy loss), `initial_rating`,
  `opp_initial_rating`, `rating_diff`, `rating_change`, `did_win`, `settings`,
  `mode`, `is_bot`/`opponent_is_bot`.
- **Current data is the full history as of 2026-08-08**: 32,409 ranked Finkel
  games, 4,908 ranked Blitz, 2,260 ranked Masters (Blitz/Masters pools were
  already exhausted well under 8k; Finkel needed the uncapped pull). 79,154
  player-game rows total in `data/games.parquet`.
- Re-run `fetch_data.py` then `build_dataset.py` to refresh with newer games.

## Visualization conventions (established via user feedback — follow these)

- Chart **titles are purely descriptive** (what's plotted), never a
  conclusion. Conclusions go in a two-part caption baked into the image,
  below the plot, via `add_caption(fig, how_to_read=..., takeaway=...)` in
  `src/viz_common.py`: muted "How to read" (mechanics) then bold "Takeaway"
  (the finding).
- **Caption takeaways should be computed from data at runtime where possible,
  not hardcoded** — one caption went stale/wrong after the 8k→32k Finkel
  refetch (a "-2 sigma outlier" claim stopped being true), fixed by computing
  the leader/z-score dynamically instead of stating a fixed number. Watch for
  this pattern elsewhere.
- Shared palette/style/caption helpers live in `src/viz_common.py` — both
  `analyze.py` and `analyze_luck_vs_skill.py` import from it, don't duplicate.
- Used the `dataviz` skill's validated palette (sequential blue for hexbin/
  count density, diverging blue↔red for signed quantities like win
  probability, categorical blue/orange/aqua/red in fixed order for the 3 game
  variants + win/loss).

## Scripts (all in `src/`, run via `python <script>.py` with venv active)

- `analyze.py` → plots 01–06: luck/accuracy distributions, luck-vs-rating,
  accuracy-vs-rating, luck×accuracy joint density, rating-change-vs-accuracy,
  per-player accuracy tail (outlier candidates). Also prints summary stats +
  writes `output/player_accuracy_ranked_finkel.csv` (all players n≥10 games,
  sorted by mean_move_delta ascending — the current best/most-suspicious
  players are at the top).
- `analyze_luck_vs_skill.py` → plots 07–10: win-rate-by-luck-decile,
  correlation-with-winning-by-rating-decile (luck vs skill vs accuracy),
  win-probability heatmap (luck × rating gap), luck/accuracy split by outcome.
- `verify_luck_mechanism.py` → pulls full move records for a 600-game
  stratified sample (`data/luck_mechanism_sample.parquet`) to reverse-engineer
  what `mean_roll_delta` actually measures. Slow (~80s, ~600 API calls).
- `analyze_luck_mechanism.py` → plot 11: naive dice-average reconstruction vs
  the API's actual luck metric, colored by outcome. Depends on the parquet
  produced by `verify_luck_mechanism.py`.

All plots land in `output/*.png` (gitignored, regenerate by rerunning).

## Key findings so far

1. **Luck (`mean_roll_delta`) is ~uncorrelated with rating** (r≈0.01–0.015
   per variant) — consistent with provably-fair commit-reveal dice.
2. **Accuracy (`mean_move_delta`) correlates strongly negatively with rating**
   (r≈-0.30 to -0.50) — has to be judged rating-conditioned, not against one
   global threshold, since the baseline shifts with skill.
3. **Luck dominates single-game win/loss far more than skill or accuracy
   does**, at *every* rating level, not just on average: standardized
   logistic odds ratio ≈7.9× per +1 SD luck vs ≈1.7× for pre-game rating gap
   vs ≈1.5× for accuracy. This holds from brand-new accounts to the top of
   the ladder (checked per rating decile). Implication: win rate / rating are
   bad primary cheat signals for a single game; accuracy is the right
   backbone signal precisely because it's the one thing decoupled from luck.
4. **`mean_roll_delta` is NOT a raw dice-value average.** Reverse-engineered
   via a 600-game full-move-record sample: a naive `mean(roll value) - 2`
   reconstruction only correlates r=0.40 with the API's actual field (should
   be ~1.0 if it were literally that), and separates win/loss far worse
   (r=0.11) than the API's own metric does (r=0.56) on the identical sample.
   **Confirmed directly by the site's developer (Paddy) via Discord**: luck
   per-move = (win% after your actual roll + best move) − (mean win% after
   best moves across all possible rolls), summed over the game. This is an
   *equity/win-probability-swing* metric off the site's solved win-probability
   table (royalur.net/solved — fully solved via value iteration), not a raw
   pip count — so it's partly position-dependent, not a pure fairness check.
   Paddy also noted a known issue: endgame rolls get outsized luck swings
   because the win% range between "rolled what you needed" and not is huge
   late in a game — this likely explains the extreme outlier points in
   plot 11.
5. There IS a tiny but statistically-significant positive rating→luck slope
   on the full 64.8k-row Finkel sample (p=0.0001; top rating decile averages
   +0.022 higher luck than bottom decile) — most likely explained by finding
   #4 (skilled players may navigate into higher-leverage positions where the
   same fair dice produce bigger equity swings), not by unfair dice.
6. Current most-accurate real player (`player_accuracy_ranked_finkel.csv`):
   ~0.061 mean move delta over 492 games, ≈-1.86σ from the population mean —
   a large enough sample to be a genuine skill signal, not a lucky streak.

## Item 1 done: perfect-player detection power test

`src/detect_perfect_player.py` → plot 12. Rating-decile-conditioned one-sample
z-test on `mean_move_delta` (bot simulated as exact 0 every game, since that's
literally "always plays solved-optimal move"; real-player false-positive rate
estimated by bootstrapping actual recorded games with replacement).

Result: bot z-score crosses a p=0.001 one-tailed flag threshold in **5-8
games at every rating decile** (bottom/mid/top: 8/5/5 games) and keeps
falling (-9 to -12 by 60 games), while bootstrapped real-player trajectories
stay flat in the 1st-99th percentile band near 0. A literal always-optimal
cheater is trivially easy to catch on accuracy alone — not a realistic
adversary. Realistic next step is a *partial* cheater (mixes in some real
play, or caps per-move luck the way Paddy discussed) rather than proving this
easy case further.

## Item 2 done: partial-cheater power test

`src/detect_partial_cheater.py` → plot 13. Model: cheater's per-game
move_delta = alpha × (bootstrapped real top-decile game), alpha=1 legit,
alpha=0 always-optimal bot. Same z-test detector as item 1, Monte Carlo
(3000 trials/alpha) over alpha grid, 60-game horizon.

Result: false-positive rate at alpha=1 is 0.2% (close to nominal 0.1%
one-tailed threshold, small inflation expected from repeated sequential
looks — sanity check passes). Detection power is ~100% for alpha≤0.6, but
**craters between alpha 0.6→0.9**: 79% caught at alpha=0.7, only 2% at
alpha=0.9. **A cheater who trims mistakes by ~10-20% is statistically
invisible to this detector within a normal number of games.** Single-signal
accuracy-based detection has a real, fairly narrow blind spot — not a solved
problem.

## Item 3 done: timing baseline (first pass toward closing the blind spot)

`src/extract_timing_baseline.py` fetches full move records for the same
600-game stratified sample as `verify_luck_mechanism.py` (same random_state
→ same games), computes per-move decision time (`states[].time` is
cumulative ms since game start; per-move time = diff from previous state).
Saved to `data/timing_sample.parquet`. `src/analyze_timing.py` → plots 14-15.

Findings:
- Forced-pass turns (no legal move) median ~1s = system/network latency
  floor; real decisions median ~3-4s — clearly separated, so timing carries
  real "thinking time" signal (plot 14).
- Decision **speed** correlates strongly with rating (r=-0.52, p≈1e-76):
  ~5s median at the bottom of the ladder down to ~3s at the top. A
  speed-based detector would need rating-conditioning, same as accuracy.
- Decision-time **consistency** (coefficient of variation across a game) is
  flat vs. rating (r=+0.06, not significant) — a candidate feature that
  *wouldn't* need rating-conditioning (plot 15).
- (Caught and fixed a bad caption here: my first draft eyeballed the left
  panel as "flat" — it isn't, r=-0.52. Always check the number before
  writing the takeaway, per the earlier stale-caption lesson.)

## Item 4 done: joint accuracy+timing detector — negative result

`src/detect_joint_signal.py` → plot 16. Stouffer-combined z of accuracy +
timing-CV, bootstrapped from the 107-row paired top-decile sample (accuracy
& CV both recorded), same alpha-sweep/horizon=60 setup as item 2. Two honesty-
separated scenarios since we have no confirmed-cheater data: (A) cheating
doesn't affect timing at all, (B) illustrative-only assumption that assist
compresses timing variability as alpha drops.

Result: **both underperform accuracy-alone at every alpha** (e.g. alpha=0.8:
55% accuracy-only vs. 37% scenario B vs. 16% scenario A). Not just the
expected "irrelevant signal adds noise" case — even the assumed-informative
scenario B hurts, because timing-CV is a much noisier metric than accuracy
at this sample size (CV of the CV values themselves ≈1.1) and n=107 is small.
Naively Stouffer-combining signals isn't free; this timing feature/sample
size doesn't clear the bar. Caught and fixed a caption here too before
shipping — first draft claimed scenario B "closes the gap," actual sim
output showed it doesn't; always check the numbers, not the expectation.

## Item 5: real ground truth + strongest signal found so far

User provided a real, self-confirmed bot game: royalur.net/game/27h7tjow
(short URL slug ≠ API public_id; had to resolve via browser + network-request
inspection of the site's internal `/api/getGame` POST endpoint → API id
`6z7257126u1c7bvw`). Bot played "first available move, as fast as possible,"
no timing camouflage, vs. the built-in "computer" mode `panda` bot (unranked,
so already excluded from our human baseline by the existing `is_bot` filter).

Findings:
- **Accuracy nailed it trivially**: `mean_move_delta = 1.114`, ~3x worse than
  even the bottom-decile *human* average (0.41). Confirms the detector
  generalizes to "obviously bad bot" the same way it does to "obviously
  good bot" (item 1).
- **Raw timing did NOT give it away**: median decision time 3.3s, CV=0.37 —
  right inside normal human range, despite the user saying there was no
  deliberate delay. This concretely confirms item 4's negative result with
  real data instead of simulation.
- **But the *pattern* of the times did**: sorted decision times are near-
  exact integer multiples of a ~368ms base period (residual std 31ms vs.
  raw std 1215ms) — a polling/tick artifact, not human variability. Built a
  proper feature for this: `quantization_tightness` (best-fit period search
  300-1500ms, residual-std / half-period). `src/extract_timing_baseline.py`
  now computes it for all 1200 rows of the timing sample;
  `src/analyze_quantization.py` → plot 17.
- **Result: real humans (n=1077) cluster at 0.53±0.03, never below 0.36. The
  confirmed bot scores 0.17 — z≈-13.5, below the single most extreme human
  in the whole sample.** This is the strongest, cleanest, *validated*
  (not simulated) signal found in the whole project — much stronger than
  raw response-time CV, which failed in item 4.
- Caveat: n=1 confirmed bot. This one bot's tick-driven architecture may not
  generalize to all bot implementations (e.g. one with jittered/randomized
  delays between actions would defeat this specific check) — but it's a
  real, cheap, easy-to-compute feature worth having in any real detector,
  and worth testing against more real bot examples if available.

## Item 6: second confirmed bot — quantization signal generalizes

User ran a second real bot (different implementation: always plays the
solved-optimal move, i.e. real-world version of item 1's simulated bot) live
against the built-in "Panda" computer opponent, game
royalur.net/game/75ziy1pq → resolved via polling `/games?mode=computer&
settings=finkel` for a new game from user `rafpifpaf` after a known start
cutoff (live games use WebSocket, not the `getGame` REST call, so the
browser-network-inspection trick from item 5 doesn't work while a game is
still in progress — poll the public API for it after the fact instead).
API id `o4fbiioeukbt21bb`.

- `mean_move_delta = 0.0` exactly (both sides — Panda is confirmed to also
  play a pure solved-optimal 0.0 policy). Lost anyway (roll_delta -0.22 vs.
  Panda's +0.25) — nice independent confirmation of the luck>>skill finding.
- **quantization_tightness = 0.19** — almost identical to bot #1's 0.17,
  both ~12-13σ outside the real 1,077-row human distribution (0.53±0.03).
  Two different bot implementations (first-available-move vs. always-
  optimal), same timing fingerprint. This is real evidence the signal
  generalizes across bot architectures, not a fluke of one script — much
  stronger footing than the n=1 case in item 5.

## Item 7 done: joint accuracy+quantization detector closes the blind spot

`src/detect_joint_quantization.py` → plot 19. Same alpha-sweep/Stouffer-z
setup as item 4 (CV version), swapped in `quantization_tightness`. Timing
and accuracy modeled as logically separate axes (a cheater's move-choice
conservatism and their input-automation method don't have to move together):
"manual" scenario = timing drawn from real human pool regardless of alpha
(honest negative control); "scripted" scenario = timing drawn from
N(0.18, 0.02), anchored on the mean of the two real confirmed bots (n=2,
std is illustrative not estimated — caveat stated in the chart).

Result: **"manual" replicates item 4's CV finding almost exactly (doesn't
help, may hurt slightly) — consistent, as expected, since human timing data
can't discriminate a cheat regardless of feature choice. "Scripted" achieves
~100% detection at every alpha, including the entire 0.7-0.9 blind spot
accuracy alone misses** — the real bots' 13σ effect size is so large it
dominates the combined z within 1-2 games regardless of how well the
accuracy channel is disguised.

Practical conclusion: for this specific pair of real bots, move-choice
camouflage (the alpha dial) doesn't matter if the input method stays
automated — the vulnerability is architectural (scripted/polled input),
not about how smart the move selection looks. Beating this detector would
need genuinely human-paced manual play, not smarter move choice. Caveat
carried over from item 6: n=2 real bots, both same broad architecture
(browser automation w/ polling) — a fundamentally different automation
approach (e.g. driven by real OS-level input events with jitter) is untested
and could behave differently.

## Item 8: third confirmed bot — spread was underestimated, conclusion holds

A third real bot game surfaced (API id `0cm1sr2sxgeebli4`, mean_move_delta
0.903, quant_tightness **0.266**, z≈-9.9). Notably looser than bots #1/#2
(0.170/0.191) — the bot-to-bot spread is real and bigger than a 2-point
sample suggested. Updated the empirical anchor from an illustrative
N(0.18, 0.02) to the actual 3-point sample mean/std, N(0.209, 0.050), in
`detect_joint_quantization.py`, and reran item 7's "scripted" scenario.

**Conclusion unchanged**: still ~100% detection at every alpha including
1.0. Even the loosest of the three real bots is nowhere near entering human
range (human sigma is 0.021-0.027; the gap is still roughly 6+ human-sigma
at minimum), so the qualitative finding survives the correction. Good
discipline check: the fix mattered enough to be worth doing (illustrative
std=0.02 was a real underestimate), but didn't change the bottom line.
Plots 17-18 regenerated with all three bots.

## Item 9: fourth confirmed bot — first case where the signals disagree

A fourth real bot game, explicitly described as "more subtle": API id
`roanhawokz4m59ak` (royalur.net/game/lwky87qz). Notably the user played as
**dark** this time (light was Panda) - first example on that side.

- `mean_move_delta = 0.175` - **human-plausible, would NOT be flagged by
  accuracy alone** (z≈+1.17 vs. top-decile baseline, z≈-0.33 vs. mid-rating
  baseline - both totally unremarkable).
- `quant_tightness = 0.372-0.374` - still a real outlier (z≈-5.9 vs. human
  mu=0.531/sigma=0.027), but far softer than bots #1-3, and for the first
  time actually *inside* the observed human range (0.362-0.588) rather than
  below it. A naive "outside observed range" check would miss this one;
  only a proper z-test against the population mean/std still catches it.
- **This is the first real case where the two signals disagree** — the
  clearest evidence yet, with real data instead of simulation, for why the
  joint accuracy+timing detector (item 7) matters rather than being
  redundant with accuracy alone.
- Updated the empirical bot-tightness anchor to n=4: mean=0.250, std=0.092
  (up from n=3's 0.209/0.050 - spread keeps growing as more real examples
  arrive, as expected). Reran item 7's "scripted" scenario with it —
  **conclusion still holds, 100% detection at every alpha.**
- Plots 17-18 regenerated with all four bots; plot 19 (joint detector)
  regenerated with the n=4 anchor.

## Item 10 done: cross-game consistency baseline (human side only)

`src/extract_crossgame_consistency.py` fetches full move records for 22-25
games each from 5 high-volume real players (chthonic, badger5751, wwwera,
paphnutius5049, thotsky1917 — chosen from the existing accuracy leaderboard,
games picked straight from `games.parquet`, no fresh API scanning needed).
`src/analyze_crossgame_consistency.py` → plot 20.

**Finding: within-player std (0.024, averaged across the 5) is barely
different from the between-player population std (0.027).** A real
player's own quantization_tightness bounces around from game to game about
as much as it differs from a completely different person. Rough variance
decomposition: if within-player variance is already ~0.024²=0.00058 against
a total population variance of 0.027²=0.00073, the *true* between-person
signature component is small (~0.012 std) — most of what looks like
population spread is just ordinary per-game noise any one player already
has, not a stable personal fingerprint.

**Practical implication**: a per-account historical-baseline test ("does
this account's tightness differ from its *own* past games") would NOT
meaningfully outperform the population-level z-test already built — there
isn't much extra personal-signature structure to exploit for this
particular metric.

**Important caveat, stated plainly**: this only establishes the *human*
side of the cross-game-consistency question. We still do NOT have a
repeated-single-bot-configuration example — the four confirmed bots are
four different implementations/configs (spread 0.170-0.373), so we can't
yet say whether a single bot script run many times would show tighter or
looser session-to-session consistency than a human. That would need either
several games from the *same* bot config, or is simply an open question.
Also unresolved: whether the within-player spread reflects true behavioral
variance or estimation noise in the tightness metric itself (each estimate
comes from ~50-150 moves; pooling many games per player to reduce estimator
noise before re-checking would help distinguish this, not done here).

## Item 11: game-phase / basic-game-theory pass (not cheat-detection - board structure)

Side quest, unrelated to cheat detection: characterize what early/mid/end
game actually *are* structurally in Royal Game of Ur, using the same API
access. `src/extract_phase_data.py` samples 20 games/rating-decile x 3
variants (finkel/blitz/masters3d, 600 sampled, 580 with usable move
records), fetches full move records, and flattens to one row per turn-event
(92,878 rows, `data/phase_moves.parquet`) with: normalized position in the
game (`rel_position`, 0=first turn, 1=last), move type (enter/on-board
move/bearoff/forced-pass), whether it captured, whether it earned a rosette
bonus turn (detected structurally: two consecutive turn-events for the same
side - no other rule produces that pattern), decision time, and running
pieces-on-board per side. `src/analyze_phase.py` → plots 21-23. "Phase" =
tercile of `rel_position` (early/mid/late), justified by plot 21 rather than
an arbitrary cut.

Findings:
1. **Board occupancy traces a clean deploy → contest → race hump in every
   variant** (plot 21): rises sharply in the first third as pieces enter,
   plateaus near peak through the middle third, falls as pieces bear off in
   the last third - i.e. the early/mid/late tercile split lines up with a
   real structural rhythm, not just move-count arithmetic.
2. **Forced-pass rate (zero legal moves) roughly doubles late-game**: ~3.8%
   early, ~3.9% mid, ~7.0% late, in every variant (plot 22). The bear-off
   race needs specific rolls to finish pieces off, so the endgame is where
   dice availability binds hardest - a structural/mobility echo of the
   already-known finding (item 4, main detection work) that the site's
   equity-swing luck metric shows outsized endgame values.
   **Masters3d is a striking structural outlier**: near-zero forced passes
   until late game (0.02% mid vs finkel's 6.4%), then it still spikes at the
   end (2.1%) - its board geometry gives far more open lanes for most of the
   game.
3. **Captures peak at mid-game in every variant** (~18.6% of on-board moves
   at mid vs ~16.4% early / ~14.3% late, pooled) - the contact zone is the
   middle third, when both sides have the most pieces live simultaneously
   (ties directly to finding 1's occupancy peak).
4. **Rosette bonus-turn rate is flat early/mid (~31-32% of turns) and drops
   late (~27%)** (plot 23) - fewer rosette-landing opportunities once most
   pieces are already borne off.
5. **Decision time is a rating story, not a phase story** (plot 23): within
   any rating quintile, median decision time barely moves across
   early/mid/late (≤0.15s spread) - no phase is inherently more
   time-consuming to play. What moves it is skill: median time drops ~0.9s
   from the bottom to the top rating quintile, and that gap is essentially
   identical in every phase. (Consistent with item 3's rating-vs-speed
   finding, now confirmed to hold uniformly across game phase rather than
   just on average.)
6. Sanity check: mean roll value stays ~2.00 in every phase (dice are fair
   throughout the game, no phase-dependent bias) - as expected from a
   provably-fair commit-reveal RNG, and consistent with item 1/2's
   luck-vs-rating findings.

## Item 11 done: DuckDB pipeline + engineered features — a real new lead

Fixed a real inefficiency first: `verify_luck_mechanism.py` and
`extract_timing_baseline.py` had each independently re-fetched the same
600-game stratified sample (same seed, never persisted). Built
`src/game_cache.py` (DuckDB-backed `raw_games` table, fetch-if-missing) so
this can't happen again — all future full-game-record work reads from
`data/royalur.duckdb` first.

`src/engineer_features.py` derives new per-player-game features directly
from the move sequence (no rules engine needed): `capture_rate` /
`captured_rate` (move has a `captured` field), `extra_turn_rate` (repeated
turn character = rosette bonus), `piece_entry_rate` / `piece_score_rate`
(move missing `src`/`dest`). Populated for the 600-game sample + the
125-game cross-consistency sample + the 4 confirmed bots (1,450 rows,
`data/player_game_features.parquet` + DuckDB table). `src/
analyze_engineered_features.py` → plot 21.

**Finding**: most new features just re-derive accuracy (the two low-accuracy
bots score low on rosette-extra-turns and piece-scoring; the two accurate
ones don't). **`captured_rate` (how often the player's own pieces get
captured) is the exception — elevated in all four confirmed bots regardless
of accuracy level**, including the most accurate one (bot4, z=+2.2; bot1
z=+2.3, bot3 z=+2.8, bot2 z=+0.6). Plausible mechanism: a pure win-
probability-maximizing move selector has no reason to specifically avoid
capture risk beyond its effect on win%, while real humans are typically
more loss-averse than EV-optimal (avoiding the visible/immediate setback
of losing a piece even at neutral-to-favorable expected value) — so this
could be a genuine behavioral fingerprint partly orthogonal to move
accuracy, not just another way of measuring the same thing.

**Caveat, stated plainly**: n=4 confirmed bots. This is a real lead worth
noting and revisiting with more confirmed examples, not a validated
detector — unlike quantization_tightness (which had a clean, unambiguous,
large effect size from the start), this pattern is real but modest (z~2-3)
and needs more data before trusting it the way item 5-9's timing signal
earned trust.

## Item 12: four more confirmed bots (n=8 total) — the picture keeps moving

Four more real bot games (royalur.net/game/{0qkyuxx8,3156vfci,t58p8pii,
jvkx8kpi} → API ids lqd9tb97z69qcr0c, sov5lr88zykx9r96, 77ld91fi289xol87,
5khlcrin9bx8byve). One used a **different account** (`raphbotting4188`, not
`rafpifpaf`). All four had human-plausible accuracy (0.09-0.26), unlike the
first batch's mix of blatant/subtle.

- **New softest single-game case**: bot #5 (raphbotting4188,
  lqd9tb97z69qcr0c) scored tightness=0.470, z=-2.3 — the closest any
  confirmed bot has come to the human region on *both* axes at once
  (accuracy z≈-0.1 against a plausible top-decile baseline too). At z=-2.3
  this specific game would NOT individually clear the -3.09 flag threshold
  on timing alone — would need 2 games, not 1.
- **Important correction to item 7's framing**: for this specific bot,
  computed the actual joint Stouffer z: z_acc≈-0.11 (accuracy near-null),
  z_tight≈-2.26, **z_joint≈-1.67 — weaker than timing alone.** Naively
  combining a strong signal with a near-null one dilutes rather than
  reinforces (division by √2 shrinks the strong signal without a
  compensating boost from the near-null one). Item 7's "joint always helps"
  conclusion holds when both signals carry real weight or timing dominates
  heavily; it doesn't hold in general, as this case shows directly.
- n=8 empirical tightness stats: mean=0.294, std=0.096 (up from n=4's
  0.250/0.092 — still growing, not converged). Reran item 7/9's "scripted"
  scenario with it — **qualitative conclusion holds** (still ~100%
  detection across most of the alpha range) but is explicitly softened in
  the chart caption: "essentially instant" now reads as "within a handful
  of games," not "immediately," given the loosest real bot needs 2 games.
- **`captured_rate` (item 11) holds up, and more cleanly**: all 8/8
  confirmed bots score positive on "captures suffered" (+0.6 to +2.8), no
  exceptions, across both accounts and all accuracy levels. Magnitude still
  varies a lot, so not a standalone detector, but the direction has now
  replicated 8-for-8 — real support for the loss-aversion mechanism
  hypothesis, promoted from "lead" to "consistently replicated pattern."
- Caught and fixed two of my own mistakes while writing this up: (1) first
  draft of the item-11 chart caption speculated the pattern would weaken
  with more data — checked the actual z-scores before shipping and it was
  wrong, all 8 are positive; (2) a botched find-and-replace left dangling
  leftover text causing a syntax error in `detect_joint_quantization.py`,
  caught immediately on rerun.
- Plots 17, 18, 19, 21 all regenerated with n=8. Chart 17 redesigned (thin
  unlabeled rug lines instead of 8 overlapping text callouts); chart 18
  uses numbered markers (1-8) instead of full labels for the same reason.
- `analyze_engineered_features.py`'s bot/side mapping was previously an
  ad-hoc DuckDB table created in a throwaway bash command (not
  reproducible) — moved into the script itself as `BOT_SIDE`, now covers
  all 8 and reruns cleanly standalone.

## Item 13 done: bot cross-game consistency + geometry-free risk feature

Two follow-ups from the "more features, using data we already have"
direction, both using the 729-game DuckDB cache (no new API/browser work).

**Bot cross-game consistency** (extends item 10, which only tested humans):
`rafpifpaf`'s 7 same-account bot games (excludes bot5, different account)
have tightness std=0.071 - **2.9x higher** than a typical human's
within-player std (0.024, item 10). Important caveat stated plainly: these
7 games were *deliberately different bot configurations* (testing various
approaches), not one fixed script run repeatedly, so this does NOT tell us
whether a real cheater running one consistent setup would be more or less
consistent than a human - the confound makes this result uninterpretable
for the real question. Genuinely inconclusive, reported as such rather than
overclaimed either direction.

**Geometry-free risk-exposure feature**: verified first that `captured ==
-dest` holds for all 1,742 captures in a 100-game sample (zero exceptions) -
meaning "was this piece landing eventually captured" is derivable purely
from the move sequence, no board geometry needed. Built an empirical
per-square hazard table by replaying all 729 cached games
(`src/engineer_risk_feature.py`). **The resulting hazard table independently**
**recovers the classic board layout with zero geometry assumptions**:
positions 1-4 and 13-14 show exactly 0.000 hazard (each player's private
entry/exit lanes), position 8 shows 0.000 hazard despite being mid-path
(almost certainly the known central rosette), positions 5-7 are most
dangerous (0.34-0.49), tapering to 0.10-0.20 approaching the exit. A clean,
independently-derived sanity check that the whole approach is sound.

Built `chosen_risk_score` = average historical hazard of the squares a
player's pieces landed on (population-calibrated, independent of whether
they were actually captured that specific game). Result, honestly reported
as a **negative finding**: correlates with `captured_rate` at only r=0.65
(real but partial overlap), and **separating the two weakens the bot
signal rather than strengthening it** - most bots score only mildly
elevated on chosen_risk_score (z=0.2-0.7) despite scoring clearly high on
captured_rate (z=0.6-2.8; only bot3 stands out on both). Conclusion:
captured_rate's signal isn't mainly explained by bots choosing objectively
riskier squares - something else drives it (timing relative to the
opponent's specific pieces, defensive support, or just noisier play) that
this marginal per-square model doesn't capture. Plot 22.

## Not yet started

- Bigger timing sample (currently only 600 games / 107 top-decile) might
  make CV informative enough to help — untested whether it's a sample-size
  problem or timing-CV just isn't a good signal here.
- **Move-choice-pattern / distribution-shape signals** — a "smurf" cheater
  faking a human-looking average might still leave a bimodal fingerprint
  (near-zero error + occasional big miss) vs. the smooth right-skewed shape
  real players show in plot 01. Not started.
- Real open question flagged in item 4: we have no confirmed-cheater data at
  all, so every cheat model here (alpha-scaling, timing-effect assumptions)
  is a guess. Any real progress on "does timing actually change under
  cheating" needs labeled examples, not more legitimate-player data.

## Item 14 done: sequential quantization detector avoids accuracy dilution

`src/detect_sequential_quantization.py` -> plot 23. The existing joint
Stouffer score had a real operational flaw exposed by bot #5: when accuracy
is neutral, equally weighting it shrinks otherwise-useful quantization
evidence. This script treats quantization as an independent detector channel
instead. It computes the strongest lower-tail standardized running mean over
the first 10 games, then calibrates that *maximum* statistic by bootstrap from
the human timing baseline (originally 1,077 rows; expanded in item 15). This controls the complete 10-game monitoring
window at alpha=0.001 (rather than accidentally giving ten separate tests a
one-game false-positive interpretation).

Power is stress-tested by independently sampling from the eight observed
confirmed-bot tightness values, and a companion sensitivity panel repeats
each individual observed score. This is deliberately not claimed to estimate
one bot configuration's stability: the eight runs used varied configurations.
The practical improvement is nevertheless clear: a timing-only flag cannot
be weakened by human-plausible accuracy, while its false-positive probability
remains explicitly calibrated across repeated checks. It still says nothing
about a human-paced/manual assistant, which has no timing fingerprint.

## Item 15 done: expanded timing baseline confirms the signal, narrows its guarantee

`src/expand_timing_baseline.py` selects 3,000 unique ranked Finkel human games,
stratified over player-rating deciles, fetches their full records through the
DuckDB cache, and writes `data/timing_baseline_expanded.parquet`. The cache now
holds 3,654 complete games and the expanded baseline has 5,450 usable
player-game quantization scores (up from 1,077). It is resumable: already
cached games are never fetched again.

Reran `detect_sequential_quantization.py` against this larger baseline. Human
tightness is mean=0.530, sd=0.029; its bootstrap-calibrated ten-game threshold
gives a 0.1023% false-positive estimate, effectively on the 0.1% target. The
empirical eight-bot stress test remains strong: 75.2% flagged by one game,
93.9% by two, and 98.8% by three. The stricter, broader human baseline changes
the softest observed bot (#5, tightness=0.470): if that exact score repeated,
it does not flag by ten games. This is a useful correction, not a failure of
the detector: automation with the stronger observed fingerprint still flags
quickly, but the current evidence does not support a blanket claim that every
near-human timing bot will be caught within ten games.

## Item 16 done: per-move reconstruction reveals a conditional shape signal

Downloaded RoyalUr's open-source Finkel solved lookup table (`data/models/
finkel.rgu`, 827 MB) and added `src/extract_move_error_features.py`. It replays
every cached Finkel game with RoyalUr's official rules engine, maps each API
move to the unique legal replay move, scores every legal alternative against
the solved table, and writes per-player-game error-shape features. On 6,898
player-games with an API accuracy value, reconstructed average loss correlates
0.9825 with the API's `mean_move_delta` (mean absolute difference 0.0382), and
all 3,654 cached games replayed with zero mapping failures. This validates the
new data source well enough to analyze its shape, while making no claim that
the two implementations are bit-for-bit identical.

`src/analyze_move_error_shape.py` -> plot 24 tests within-game loss spread
after matching a game to 200 human games with similar reconstructed mean loss
and decision count. Result: **bots 6-8 are +5.83, +7.31, and +7.26 z above
their matched human loss spread**. They have human-plausible mean accuracy but
an unusually lumpy mix of many perfect moves and rare large misses - the
specific camouflage fingerprint hypothesized in the unfinished move-choice
work. The pattern does **not** generalize to all eight bots (only 3/8 exceed
+2 z; bot2 is instead perfectly flat), so this is a conditional feature, not
a standalone detector. Next needed: calibrate an account-level false-positive
rule for the residual and test it against more fixed bot configurations.

## Item 17: four more confirmed bots (n=12) narrow the timing claim and extend move-shape support

New games supplied as `/game/{3jctbktp,vsj05gey,t0i9owq1,6ex6jmuz}` were
matched in that chronological order to API games `cn500f5kt9cgics0`,
`el705tttot560exz`, `3sb47e6u6odorq9n`, and `dpud558w17lml4g4` (one light-side
and three dark-side runs). The current site endpoint did not resolve those
lobby slugs directly, so URL-to-ID pairing remains an explicit timestamp-based
assumption; the aggregate results do not depend on the pairing.
Their move deltas are all low/human-plausible (0.059-0.088). Their timing
tightness values are 0.549, 0.446, 0.461, and 0.492: the first is fully
human-like, and the others are much softer than the initial bot set. Updated
the sequential timing stress distribution to all 12 bots: power falls to
49.9% by one game, 70.0% by two, and 82.3% by three. Timing quantization is
therefore a valuable but clearly non-universal automation signal.

The move-shape residual is more encouraging on this batch: bots 9, 11, and
12 are +2.41, +2.11, and +4.07 after controlling mean loss and move count
(bot10 is +1.37). Combined with bots 6-8, this makes 6/12 confirmed bots
positive at +2 z or more. `captured_rate` also remains positive for all 12
(+0.3 to +2.8). Both remain supporting signals pending account-level false-
positive calibration and repeated fixed-configuration bot runs.
