# flight-replay roadmap

What comes next. Each stage ends with something that can be run and checked;
a stage is done when its acceptance points pass, and the next one does not
start before that. What exists now is described in
[ARCHITECTURE.md](ARCHITECTURE.md) and [SCENE.md](SCENE.md); the stages
already built, with their acceptance results, are in [HISTORY.md](HISTORY.md).

## Release

- 0.4.0, the first release as flight-replay (the version line continues
  flight-hud's 0.1.0 to 0.3.0): a tag `v*` builds the package
  and publishes it to PyPI (`.github/workflows/release.yml`), once PyPI
  knows the repository as a trusted publisher.
- Publishable sample log and footage, example configurations. When a flight
  with stock PX4 firmware and onboard video is available, a new anchor with
  footage replaces `tests/anchors/stab-30s/`.

## Instrument overlay

- **Transparent layer.** The HUD alone, for a video editor.
- Angle of attack from the ESKF estimate in the `aoa-chart` layout, once its
  field in the log is known (the vane is the only series for now).

## 3D replay scene

### Picture in picture (S4)

Two pictures in one frame, either of which can be the main one (the owner's
decision, 2026-12-13):

- the 3D scene as main, with a smaller picture above one aircraft's panel
  of the bottom strip, the same width, framed in its colour: a cockpit view
  from the 3D scene or the aircraft's onboard video, with a HUD layout that
  draws only shapes (horizon, a few pitch bars, flight path marker,
  a centre mark). The numbers are in the panel under it, not repeated small;
- the onboard video with the full HUD as main, with the 3D scene small as a
  outside view (aircraft, line of sight and cones still read when small);
- side by side, half each.

Swapping main and inset is an option of the scene file; a shot may swap
them for the moments that matter.

Built (2026-12-14, `[overlay.inset]`, off by default): the first, with the
cockpit view from the 3D scene above each aircraft's panel (both, or one),
80 degrees wide, the HUD's lean symbols over it and the own scoring cone as
a ring round the nose, glass edge and a callsign tab. The labels keep off
the pictures, and since 2026-12-14 the framing cameras and blends do too
(`[overlay.inset] camera`: above, the default, or corners). Built
2026-12-15: the other two layouts with the cockpit from the 3D scene
(`main = "cockpit"`: the cockpit large with the onboard HUD trimmed, the
outside view small with the line of sight; `split`: half each) and a
shot's own `main`, which swaps the pictures with a cut. To come: the
onboard video as a picture, large or small. Camera work: `scene direct` (2026-12-14) proposes shots by
measurable rules with a pace (calm, normal, lively), all kept as options;
which pace suits which clip the user decides on the real recordings and
data. Since 2026-12-15 it plans in video time, keeps the aircraft clear
of the title, clock and strip, and offers blends, slow motion over the
scoring and a hold at the win as options. Not yet: fleet scenes.

### Screen zones (with S4)

The overlay is laid out in zones instead of each element finding its own
place: title top left; clock and tempo rate top right; a strip along the
bottom (A's panel, range and closing speed in the middle, B's panel: the
head-to-head strip `[overlay.strip]`, built); above the
strip the inset picture on either side and the tempo captions and tape in
the middle. The moving data blocks keep off every zone (as they keep off
the title, clock, strip and tempo captions now). Built: the tags (callsign
tab and SCORE), the strip with each value in aviation units and its metric
value small under it, the captions and tape lifted above it, the inset
pictures over the panels, which both the labels and the camera's framing
keep off, and the layouts that swap main and inset (2026-12-15). A fleet scene, with more
aircraft than two panels hold, keeps the values in the blocks.

### Environment options (S5)

Map tiles on the ground (the tile cache already exists), terrain height,
markers for a runway or an arena. Each is a variant of the environment that
can be chosen in the scene file.

### Fleet and overlay

- A "ghost" run drawn half transparent next to a solid one in the same
  picture (possible today only as two groups with their own opacity in one
  track file); values that belong to the whole scene rather than to a
  flight; labels for every flight.
- Camera work for fleet scenes: several shots, blends and holds as in the
  game, plus ways to travel with the group.
- In the pursuit overlay: user channels in labels and in the strip.
- The data blocks' drawn path (from a review of 0.5.0): a last check after
  smoothing and keeping inside the safe area, with a local repair, so that
  `max_speed`, `dwell` and keeping clear hold where they can and the rest
  is reported; a bound on the search grid (a small `max_speed` makes it
  large); scenes unlike the two pursuit games it was tuned on (reversed aircraft
  order, fast pans, close passes, narrow frames, 60 fps, more aircraft).
  Blocks are gliding most of the time (about three quarters of the time on
  the pursuit games): fewer small corrections may be calmer still.

### The narrow tag and the placement

The planner's costs were tuned with the tag of 0.6 to 0.11 (a plate, the
callsign in a tab). The default tag since 2026-12-24 is narrower (a
capsule with Score alone, no callsign where the strip names the aircraft)
and is placed
otherwise: with the callsign left out, in the synthetic directed game one
tag rests on the line of sight for about 0.1 s (near 9.2 s,
`offscreen = "edge"`), which the wide tag does not. The placement tests
pin `callsign = true`. To look at: the costs for the narrow tag; with no
leader drawn (`identity = "stain"`) a tag far from its aircraft is tied to
it by the stain's end and colour alone, so a shorter greatest distance may
serve; with `identity = "leader"`, a least length for the leader, which
carries the colour and is hard to see when short, and text without a plate
over the symbols of a large cockpit picture.

### Moving control surfaces

Ailerons, elevator, rudder and flaps that move with the data (asked for by
the user; not yet placed in a stage). The turning is built
(`[[models.NAME.moving]]` in [SCENE.md](SCENE.md): which parts turn about
which hinge line, driven by which channel, with gain and offset; first used
for a folding wing). What is left:

- the model's surfaces as separate parts. A CAD model often has only the
  cut lines of the surfaces, not the surfaces as separate solids; they must
  then be split off in CAD or cut from the mesh along those lines;
- deflection channels. A ULog has actuator outputs; an ACMI file needs the
  simulator to write them as extra properties.

## Open points to settle with the user

- Meaning of the custom topic fields in the development log (`debug_array`,
  `debug_vect`, `my_angle_data`), needed for a user profile for that log
- Where the airspeed, altitude and vertical speed commands are in the
  development log (it has no `tecs_status`)
