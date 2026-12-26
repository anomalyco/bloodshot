# Bloodshot Studio

A window for the part of filmmaking that words are bad at: how slow, how bright, how far. You drag,
the film answers, and the result leaves as Blood.

```sh
bloodshot studio                      # opens celadon, built into the CLI
bloodshot studio my_film              # any film of the checkout you are in
```

This page is the plan and the state of the prototype. [What works today](#what-works-today) lists
exactly which parts are real.

## The idea

**The `.blood` file is the film.** Studio has no project file and no document of its own. A film is
still one function from time to a frame. Studio holds a list of `--set` values on top of
it, and everything it hands out is something you could have typed.

Motion Studio is loved because a curve you can see beats a curve you describe, and because the
result is code you paste. Remotion Studio is loved because the preview is the real program, with its
real inputs in a panel beside it. Studio takes both and adds two things neither has: the frame is
path traced by the renderer that will deliver it, and the film's own verifier reports next to the
picture while you drag.

**Studio never edits your source.** It writes a patch and shows it to you. Applying it is a command
you run, or a sentence to your agent.

## How it works

```text
 bloodshot studio                          the film's own executable
┌──────────────────────────┐  JSON lines  ┌──────────────────────────┐
│ window, playhead, edits  │ ───────────▶ │ --view-worker            │
│ curves, patch, brief     │ ◀─────────── │ rebuilds the scene from  │
│                          │ pixels, info │ `sets`, draws one frame  │
└──────────────────────────┘              └──────────────────────────┘
        │  same executable, same --set
        ├──▶ --lint --json      verdict and first finding
        ├──▶ --still, --render  delivery
        └──▶ --view-worker      the original, for A/B
```

The film is always another process. If it crashes, Studio starts it again. If it stops compiling, the
last good picture stays up. Either way the playhead, the orbit and the edits stay where they are. The interface is Blood and `pkg/ui` on Metal,
in the same binary as the rest of the CLI.

Two loops, and it matters which one you are in:

| Loop | What you changed | Cost | What happens |
| --- | --- | --- | --- |
| Drag | a control, a curve, a cue | one frame | The worker binds the new values, rebuilds the scene and draws. Nothing compiles. |
| Rebuild | the source | 4 to 7 s | Studio sees the file change, builds the film, swaps the worker and keeps your place. |

On an M4 Pro, Celadon answers a dragged control in about 10 ms at 960×540 and one sample, then
refines to 128 samples once you let go. The rebuild figure is that film after a one-line edit.

A film opts in to the first loop by implementing `LiveFilm`: `bind` declares its controls on
`FilmParams`, `scene` builds from the stored values, and `main` calls `run_live_film`. See
[`celadon.blood`](../src/examples/flagship/celadon.blood). Other films open, play, verify and
render. They have nothing to drag.

## Getting the work back out

| You changed | You get |
| --- | --- |
| Any control | The `--set` flags, or a `params.json` for `--params-json` |
| A control declared once with a literal default | A unified diff of that default, for `git apply` |
| A timing curve bound to a control | The same diff, with the `Ease.Bezier { .. }` expression |
| A spring, or a curve no control owns | The Blood expression, copied |
| Anything else, or a default Studio cannot find exactly once | Its name, to change by hand |

The diff comes from a reader that skips comments and strings and matches the control's `name`
field. When a name matches twice it refuses rather than guesses.

**Copy for Agent** puts the frame, beat, edits, pins, selected part, verdict, a command that
reproduces the still, and the patch on the clipboard as Markdown. It works with any agent because it
is only text. A local model could later sort pins into "timing", "light" or "layout" before the copy.
Nothing in Studio may depend on a hosted service.

## The window

- **Stage.** The rendered frame, orbit for 3D films, A/B against the authored defaults, thirds and
  safe areas, pins with notes.
- **Left.** Films, beats and cuts, 3D parts.
- **Right.** Params, Curves, Inspect, Source.
- **Timeline.** Beats and cuts, every timed control as a bar you can slide, named motion tracks, and
  the peaks of the film's delivery mix. A silent film says so.

| Key | Does | Key | Does |
| --- | --- | --- | --- |
| `Space` | play, pause | `F` / `Z` | fit / 100% |
| `J` `K` `L` | reverse, pause, forward | `C` | A/B with the original |
| `←` `→` | one frame, ten with `⇧` | `G` | guides |
| `[` `]` | previous, next beat or cut | `A` | drop a pin |
| `I` `O` `X` | in, out, clear | `0` | reset the orbit |
| `1` `2` `3` | left, timeline, right panel | `Tab` | next inspector tab |
| `R` | rebuild | `V` / `S` | verify / still |
| `⌘E` | render | `⌘C` / `⌘S` | copy for agent / save `params.json` |

Drag the stage to orbit, `⇧` or right-drag to pan, scroll to move closer.

Everything lands in `target/studio/`. `--snapshot out.png` paints the same window offscreen and
exits, and `--press`, `--drag` and `--key` go through the same input code first, so an agent can
operate Studio and look at the result.

## What Studio will not become

- **A keyframe editor.** Timing lives in code as cues, curves and springs. Studio moves the ones the
  film names.
- **A modeller or a compositor.** No sculpting, no node graph.
- **A second source of truth.** No project file, no hidden state, no silent writes.
- **A web app.**

## What works today

| Part | State |
| --- | --- |
| Drag number and time controls, toggles, choices and colours, and see the film change | Works for `LiveFilm` films. Celadon is the only one so far. |
| Text and `vec3` controls | Shown, not editable |
| Bezier editor with handles, presets, overshoot, landing time and speed | Works, bound to the first `ease` control of the film |
| Spring editor | A sketch: real spring maths and a copyable expression, not bound to a film |
| A/B, guides, pins, zoom, orbit, click a part to read its material | Works |
| Verify, still, render with in and out points | Works, through the film's own command line |
| Beats, cuts, timed controls and audio peaks on the timeline | Real data. Playback is silent. |
| Named motion tracks on the timeline | Read from the film, not draggable. Neither bundled film names one. |
| Diff, flags, `params.json`, agent brief | Works |
| Rebuild on save | Watches the film's own file, not the modules it imports |
| Layers | 3D parts by index. 2D films list none, and parts have no names yet. |

Playback of a path-traced film shows one-sample frames, and drops frames when a frame takes longer
than its slot. Tested on macOS only.

## Roadmap

**Phase 0, this prototype.** One film proves the loop from drag to patch.

**Phase 1, daily use.** Convert the example films to `LiveFilm`, and relaunch with `--set` for
the ones that are not. Watch imported modules. Play sound in sync. Edit text and `vec3`. Fold
Studio into one `bloodshot dev` command once the folder move and the next Blood release land.

**Phase 2, the timeline earns its space.** Names for 3D parts and a tree of 2D nodes, from
the verifier's own layout data. Draggable cues with snapping to a `BeatGrid`. Springs as a
control type. An **Apply** button that runs `git apply` on a clean file, once the patch reader has been
right for long enough to trust.

**Phase 3, finishing.** Scrub audio. A render queue. Depth, normal and albedo views, and materials
you can tune in place. A socket an agent can hold open instead of a clipboard.

The order follows one rule: a feature waits until its result can leave as Blood.
