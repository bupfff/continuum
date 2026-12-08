# M45 development: Sponza's first seconds back

Development before M45 gate 1 (`experiments/room3d/src/bin/m45_gate1.rs`,
stub `759f3a4`). Sponza at 1280×720 under `Renderer`'s defaults, from cold,
as the scorecard runs it (`SC_ONLY=sponza SC_QUALITY=0`).

## The bisect

Since M42's scorecard Sponza's pixels without a page fall under 1% at
4.7–4.8 s from cold, against 1.26 s in M33's. `git bisect` over M33 → M44
(each commit's own scorecard, built in a separate worktree; a commit was
bad over 3 s):

| Commit | Under 1% (frames) |
|---|---|
| `60d8d06` M33 | 1.27 s (41) |
| `5ba7bfe` M39 G1 stub | 1.35 s (42) |
| `3f8779a` M39 G2 | 1.34 s (42) |
| `1bf6c5d` after M39 G3 | 1.34 s (42) |
| `eaa1f9f` M38 G2 stub | 1.34 s (42) |
| **`f975558` M38 G2 development** | **4.79 s (68)** |
| `b8ddaa2` M38 G2 | 4.78 s |
| `cc95d9e` M40 | 4.80 s |
| `4ffb3a7` after M44 | 4.82 s (66) |

`f975558` added the guess for a pixel without a page at any mip (a shadow
ray to each light's centre, four rays to the sky that read the cache
where they land), the edit's budget rules and an 80 ms frame ceiling. At
M44, with the edit's parts off (`CONTINUUM_EDIT=none`) Sponza still took
4.66 s; with the guess commented out, 1.35 s (42 frames), and its images
from cold against settled 420.9% / 225.1% / 62.9% / 17.7% at 0.25 / 1 /
4 / 16 s, against 370.4% / 341.6% / 149.9% / 14.0% with it.

The guess runs on every pixel without a page: at a cold start nearly all
of them. Sponza has movers, so it shades through the compute module's
pass, whose rays walk the hierarchy: its frames from cold took about 70
ms against 32, and the cost model gave the bake less of each frame (66–68
frames to under 1%, against 42).

Sponza's settling again after its walk ("not within the cap" since M42's
scorecard) is older: M33's run settled again in 23.7 s, `5ba7bfe` (M39
G1's stub) not within 30 s. Not this bisect's.

## The guess only while few pixels lack a page

`CacheOptions::guess_share` (0.05 by default): the guess runs in a frame
only while the share of pixels without a page, as last read back, is at
most this; otherwise, and until the first read-back, such pixels are lit
unshadowed (as before M38). The guess costs in proportion to the pixels
it runs on, so under the threshold it stays cheap; the share read back
lags two frames, so an edit's own frames keep it (the share before the
edit is about 0). One bit (`indirect.z` bit 1; `extra.x` and `extra.y`
are full); `CONTINUUM_GUESS_SHARE` overrides it for development.

Sponza from cold, one start per value (`M45_SHARES`; images against a
fresh renderer settled):

| `guess_share` | Under 1% (frames) | Image at 1 s | At 4 s |
|---|---|---|---|
| 1 (as M38–M44) | 4.74 s (66) | 343.0% | 148.7% |
| 0.2 | 1.36 s (40) | 225.4% | 50.2% |
| **0.05** | 1.37 s (40) | 225.4% | 57.7% |
| 0.01 | 1.26 s (37) | 161.6% | 48.2% |
| 0 (never) | 1.44 s (44) | 225.5% | 63.5% |

Any value up to 0.2 restores the cold start: the share falls from nearly
all pixels to under 1% within a few frames, and the guess's cost follows
it. The images' spread between values is one start's (the marks fall
between frames). Sponza's first frame from cold 96–100 ms against 386–398
ms with the guess always (M38 gate 2's cold starts below).

M38 gate 2's benchmark, its rehearsal (one start of each session), with
the guess always (`CONTINUUM_GUESS_SHARE=1`) and at 0.05: criterion 4 (no
broken frames) and criterion 1 (exact) pass both ways, with the same
worst frames after each edit (E1 10.3% from the reference against 16.6%
before the move; E8 34.9% against 42.3%): the edits' shares stay under
0.05, so they keep the guess. Criterion 2 (cheaper than recomputing)
fails both ways, as parked in M38 (E1 0.507× and 0.445×; E8 0.250× and
0.332×, its spread). 8.8 and 8.0 min.
