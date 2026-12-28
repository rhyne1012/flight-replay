# Changelog

## Unreleased

### Added

- `[environment.runway]`: a plain flat runway on the ground of a 3D scene
  (length, width, place, heading, simple markings). Off by default.
- `[overlay.curves]`: two named values of one aircraft (any two channels of
  the file) and their curves on a plate along the bottom of a 3D scene, with
  marks on the time axis. Off by default. The curves and marks appear with
  the flight; nothing later than the frame is drawn. Example:
  `examples/scenes/two-values.toml` with `scripts/make_two_values_acmi.py`.

### Fixed

- An aircraft up to 0.05 m below the ground keeps its shadow: recorded wheels
  on a runway are often some millimetres under it, and the shadow flickered.

## 0.13.0

### Changed

- The look of a fleet scene follows the pursuit scene's, chosen by the user
  on 2026-12-25 from frames and clips (docs/SCENE.md, "The fleet's look",
  lists the settings that give the look of 0.12 back). A fleet scene file
  that leaves any of these unset now gives another picture (one that sets
  only `ground_style = "grid"` gets the meadow fields in place of the dark
  surface; one that sets only the grid's `color` gets the fields over it,
  as `fill` is now `"fields"`); each earlier value is still an option:
  - ground and sky: `[environment]` has the pursuit scene's defaults
    (`palette = "meadow"`, `ground_style = "grid"` with lines every 20 m
    over fields). Before: `palette = "clear"`, `ground_style = "fields"`,
    and a dark grid of its own, whose values are now written out in the
    scene file. As in a pursuit scene since 0.12.0, `[environment.grid]
    minor` is 20 where it was 10, so a file that sets `major` alone must
    give a whole multiple of 20 or set `minor` too (`major = 50` alone is
    refused with that message);
  - colour: `[fleet.color] colormap = "blue-orange"` (new: blue, pale,
    orange, which stand out from the meadow and from each other for
    colour-blind eyes). Before: `"trim"` (green, yellow, red). A counter's
    bar is blue (`color`; before: green `#22d65a`);
  - `[annotations] plate = "clear"` (new option: `clear`, `glass`,
    `flat`): counters and the lane strip are capsules of the overlay's
    glass with thin rules for bars, the legend is on a rounded plate, and a
    label is a small capsule stained with its flight's colour, without a
    leader. Before: `"flat"`, square dark plates with thick bars;
  - one face: title, lines, captions and clock in B612
    (`[annotations.title] font`, the new `subtitle_font`; before: Barlow
    Semi Condensed).
- `subtitle_font` of `[overlay.title]` and `[annotations.title]` is unset
  by default: B612 Regular under the default `font`, and a `font` of the
  file's own serves both lines again, as before 0.12.0.
- README pictures of the fleet scenes made again (`fleet-meadow.webp`,
  `fleet-meadow.jpg`, `compare-meadow.jpg`; the earlier files stay for the
  released pages that show them).

### Fixed

- Trails run under the strip's glass, as 0.12.1 said: they were still cut
  at a rectangle round the bar (only the tags let them through).
- Cockpit pictures on a frame too narrow for them beside the bar (a square
  or portrait frame) sit above the bar; they were drawn over its ends.
- `[overlay] plate = "flat"`: the stain at the bar's ends is square as the
  plate is (it had the capsule's round corners).
- Documents: a data block and the readout on the line of sight cut the
  trails whether or not they are glass; with the default tag
  (`identity = "stain"`, no callsign) `score_zero = "hide"` or
  `score = false` leaves nothing to draw, where the help said "the tab
  alone"; the settings that give the look of 0.11 back now list the
  callsign, units, strip rows and trail style too.

## 0.12.1

### Changed

- A trail that meets a tag or the strip runs under their glass instead of
  stopping at a rectangle round them, which showed round a capsule
  (`[overlay.trail] plates = "under"`, new; `"cut"` is the trail of
  before). Blocks without glass cut the trails as before. README pictures
  made again.

## 0.12.0

### Changed

- The default look of a scene, chosen by the user on 2026-12-24 from the
  clips of a pursuit study. A scene file that sets none of these now gives
  another picture; each earlier value is still an option:
  - ground and sky: `[environment] palette = "meadow"` (new: the sky of
    `clear` with few clouds, haze 7 km off, six light field colours) and
    `ground_style = "grid"` with lines of one weight every 20 m over
    `fill = "fields"`, `contrast = 0.6`. Before: `palette = "clear"`,
    `ground_style = "fields"`; the dark grid of 0.10 is written out in
    docs/SCENE.md, "The default look";
  - units: `[overlay] units = "metric"`, and metric speeds are m/s (km/h
    with `speed_unit = "km/h"`). Before: `units = "aviation"`;
  - the strip: `[overlay.strip] rows = ["speed", "height"]`. Before:
    `["speed", "height", "g", "off_angle"]`;
  - the tag: the callsign is left out where the strip names the aircraft
    (`[overlay.label] callsign` unset). Before: `callsign = true`;
  - trails: `[overlay.trail] style = "line"`. Before: `"dots"`.
- The overlay's look, chosen by the user on 2026-12-24 from sample frames
  and a clip (docs/SCENE.md, "The overlay's look", lists the settings that
  give the look of 0.11 back). Each is the new default of an option whose
  earlier value stays:
  - one face: the title and clock in B612 (`[overlay.title] font`, the new
    `subtitle_font`, `[overlay.clock] font`; before: Barlow Semi Condensed);
  - `[overlay] case = "mixed"` (new): units in lower case and `Score`,
    `Opp`, `Angle`. Before: `"caps"`;
  - `[overlay.label] identity = "stain"` (new): the tag is a small capsule
    of the bar's glass with no leader, stained with the aircraft's colour
    at the end beside the aircraft; the stain runs along the glass while
    the tag passes the aircraft. Before: `"tab"`. Also new: `"leader"`
    (text alone, the leader in the aircraft's colour);
  - `[overlay.label] backing = "shadow"` (new, for `identity = "leader"`
    and `"tab"`): the tag's text on a soft shadow, no plate. Before:
    `"plate"`;
  - `[overlay.strip] layout = "bar"` (new): the two panels and the range on
    one short bar of glass in the middle, each end stained with its
    aircraft's colour. Before: `"panels"`. With the bar the cockpit pictures of
    `[overlay.inset] place = "panels"` sit in the bottom corners beside it;
  - `[overlay.tempo] readout_style = "capsule"` (new): the rate in white on
    a small capsule of glass beside the clock. Before: `"tab"`;
  - `[overlay.inset] name = "none"` (new) and `frame = "line"`: no callsign
    in the picture's corner and an edge in the aircraft's colour. Before:
    `"tab"` and `"glass"`.
- Fleet scenes keep their look: `clear`, `fields`, and the dark grid when
  `ground_style = "grid"` (`FleetEnvironment`, `FleetGridConfig`).
- README pictures of the pursuit game made again in the default look
  (`docs/images/pursuit-meadow*`); the earlier ones stay for the page of
  0.11.0.

## 0.11.0

### Added

- Parts of a model that turn with the data (`[[models.NAME.moving]]`): the
  named parts of the model file turn together about a hinge line (`pivot`,
  `axis`, in model axes), by `gain` times a channel of the aircraft plus
  `offset`, in degrees. A folding wing driven by a custom ACMI property
  (`channel = "user.WingAngle"`) and a control surface driven by
  `aileron.left` are the same table. The turning parts cast their own
  ground shadow and count in the coverage pass. `scene check` lists a
  model's parts and what turns them. Fleet scenes draw the model rigid.
- A camera mounted on the model for the aircraft's own picture
  (`[models.NAME.view]`: `position`, `pitch`, `yaw`, `own_model`): under a
  wing or on a tail boom looking down and ahead, with the aircraft itself in
  the picture if asked; `symbols = "viewfinder"` draws a camera's marks
  over that picture instead of the HUD symbols, with a box round each other
  aircraft in view, `"none"` nothing; `fov` is that camera's own field of view.
  The mounted camera is also that aircraft's picture as the large one
  (`[overlay.inset] main = "cockpit"`, a shot's `main`) and as half the
  frame (`split`).
- `[overlay.inset] place = "corners"` (with `width`): the pictures in the
  bottom corners of the safe area, in any scene, without the strip. The
  default `panels` is as before.
- `model.Joint`, `model.Mount`, `Model.joints`, `Model.mount`, `Model.eye`,
  `Model.split`, `model.merged_parts`, `inset.corner_panels`,
  `cockpit.seen_from`, `Layout.with_mount`, `Layout.camera`.

### Changed

- Wording. The project replays flights, and its words now say so: the
  two-aircraft scene is a *pursuit game* with a *scoring aircraft* and its
  *opponent*, *scoring time*, a *marker*, *close passes* and *closing
  speed*. The terms, and the words no longer used, are in
  [docs/TERMINOLOGY.md](docs/TERMINOLOGY.md); a test keeps to them. This
  changelog and docs/HISTORY.md were reworded too.
- On screen: `SCORE` (own scoring time), `OPP` (the opponent's scoring
  time) and `ANGLE` (the nose-to-opponent angle) in place of the three
  earlier words. Tags and blocks are a little wider for it.
- Scene file names, the old ones still read (`scene check` lists the ones a
  file uses): `[overlay.marker]` with `close_time`, `[overlay.label]
  opponent` and `score_zero`, `[cone] state = "ring"`.
- `scene events`: the text says `pass` and `total`; the JSON keys are
  `game`, `scoring_time_s`, `close_passes`, `closing_peak_ms` and
  `closing_peak_t`. The contact sheet's tick says `pass`.
- Scripts `make_pursuit_acmi.py` and `make_games.py` (kinds `follow` and
  `weave`); the README's pictures are `docs/images/pursuit-clear*`, made
  again with the words above. The pictures kept for the PyPI pages of
  earlier releases (the tag, glass and first looks) are removed: those
  pages no longer show their pictures.
- Python names: `events.game_events`, `events.GameInput`, `plan.Game`,
  `plan.game_of`, `state.scorers`, `CraftState.score`, `.scored_on` and
  `.in_zone`, `elements.draw_marker`, `config.MarkerOptions`,
  `Measures.closing`, `look.SCORE_WORD`, `OPP_WORD` and `ANGLE_WORD`.

## 0.10.1

### Fixed

- The camera director keeps a blend's turn, roll and pull-back tables for
  each picture it frames: a small outside picture (when the cockpit is the
  main picture) no longer takes the main picture's, or the other way round.
- Whole-number readouts (speed, height, off angle, range) write a negative
  value with the true minus sign, as the other readouts do, and a readout's
  width keeps room for a minus only when one is shown.
- `scene events`: turns are measured on the grid's usual step, so an
  aircraft appearing just after the start no longer hides every turn.
- A tile source's `url` must contain `{z}`, `{x}` and `{y}` and no other
  placeholder (a `{s}` subdomain is written out in full; an integer format
  such as `{z:02d}` is fine): such a URL is a layout error, not a crash in
  `hud tiles`. A source `name` of only dots is refused (it would put tiles
  outside the tile cache), and `tile_size` is a positive size that only
  records the source's (every tile is drawn on the 256-pixel grid).
- The `--jobs` hint keeps the case of its words ("GPU memory", "MB").
- `model convert`: the help and docs name where the model goes without
  `FLIGHT_REPLAY_DATA` (`~/.cache/flight-replay/models/<name>/`, or under
  `$XDG_CACHE_HOME`).

## 0.10.0

### Added

- Camera mode `world`: a camera fixed in the world, looking at a point
  (`east`, `north`, `height`) from a `bearing`, `elevation` and `range`,
  never moving. A coordinate left out is the middle of the chosen
  aircraft's tracks; with `range` left out, the distance is the nearest
  that keeps their tracks over `span` (default: all their data) in frame
  less `margin`, clear of the overlay's pictures; where that is under the
  ground it stands on the ground further out, as `fit` does.
- `[environment] haze_distance` and `cloud_cover` set the haze and the
  clouds over the palette's own (the default); the shared palettes, which
  the HUD's background also uses, are not changed.
- Label and mark options, each off by default: `[overlay.label] callsign =
  false` (a tag of the aircraft's colour and its SCORE time, without the
  callsign), `score_zero = "hide"` (no SCORE time while it is zero),
  `size` (the labels at the aircraft larger or smaller) and
  `[overlay.marker] color = "scorer"` (the brackets in the scoring
  aircraft's colour).
- Fills under the grid ground: `[environment.grid] fill` = `plain` (the
  default, as before), `grass`, `mown`, `patch` or `fields` (fields of one
  to four squares a side in the field colours, under the same lines), with
  `contrast` for how far their colours spread. `[environment] fields` sets
  the field colours in the scene file. Scene textures are cached under a
  key of every setting they read and of the code that makes them.
- `[overlay] speed_unit`: speed and closing speed in `m/s` (or `kt`,
  `km/h`) whatever `units` says, the speed tape of the HUD over a large
  cockpit picture too; `auto`, the default, follows `units`. The
  small second value stays the other system's and is not repeated in the
  same unit.

## 0.9.1

### Changed

- The slow-motion rate by the clock stands out: `[overlay.tempo]
  readout_style`, default `tab` (the rate dark on a cyan tab joined to a
  glass plate under the clock). `text` (as before), `large` and `plate`
  are kept. The tempo cue is now drawn before the clock, so the clock sits
  on the tab's plate.
- Plates are lighter by default: `[overlay] plate = "clear"` (light
  frosted glass: 30 % tint instead of 55 %, twice the blur, the colour
  under it a little richer, a soft shadow under its text). The darker
  glass of 0.6.1 to 0.9.0 is `plate = "glass"`; `flat` is kept.
- README pictures show the light glass and the tempo tab
  (`docs/images/pursuit-clear*`); the `pursuit-glass*` and `pursuit-inset.jpg`
  pictures stay for the earlier releases' pages.

## 0.9.0

### Added

- Layouts (`[overlay.inset]`): `main = "cockpit"` shows one aircraft's
  cockpit (`whose`) across the frame and the outside view in its small
  picture, tab "3D", with the line of sight; `split = true` puts the
  outside view in the left half and the cockpit in the right half, strip
  across both. `main_symbols` chooses the HUD over the large cockpit:
  `hud` (the onboard HUD trimmed: attitude, heading, speed and height
  tapes; the default), `full`, `lean`, `minimal` or `none`.
- `[[shot]] main`: a shot's own large picture (scene or cockpit), so a clip
  can swap the pictures and back; a swap is a cut, checked by
  `scene check`.
- `scene/layout.py`: the `Layout` shared by the renderer, the projector and
  the overlay; `cockpit.ViewPass`, a view rendered into its own target.

### Changed

- `scene check` checks the outside view at its displayed size (half the
  frame when split) and leaves out shots with the cockpit large.
- `scene direct` refuses scenes with these layouts: it plans the outside
  view.
- The cameras that frame a group (`fit`, `top`, `follow`, `fixed` with
  zoom, and blends that keep aircraft in view) leave out an aircraft whose
  data has not started or has ended while another they frame still has
  data (`Tracks.present`), instead of keeping its last position in frame;
  `scene check` no longer reports it lost then.

## 0.8.0

### Added

- `scene direct`: chooses the shots of a pursuit game from the game by measurable
  rules (what a viewer sees of both aircraft, who is behind whom, the cost of
  each change) and writes them into a scene file; `--pace` calm, normal or
  lively, `--closeness`, `--plan auto|fit|greedy`; `--blend` (blends where
  they fit), `--slow` (slow motion over the scoring) and `--hold` (the win
  held still), all off by default. See DIRECTING.md, "Automatic direction".
- `scene/direct/`: `measure` (screen measures of a camera plan, whatever
  each camera frames, including time under the title, clock and strip),
  `plan` (candidates and the planner, in video time), `finish` (blends,
  slow motion, the hold), `write`.
- `Scene.screen_zones()`: the overlay's title, clock, strip, picture and
  caption zones in device units.
- `scripts/make_games.py`: synthetic pursuit games of ten kinds and their turned,
  mirrored and resampled variants.

## 0.7.1

### Added

- The framing keeps the aircraft from under the cockpit pictures
  (`[overlay.inset] camera`): `above` (the default) keeps them above the
  pictures' top edge and frames them in the band above it, moving the
  camera down the picture without turning it; `corners` keeps them out of
  the two pictures only; `none` frames as before. `fit`, `top`, `fixed`
  with `zoom` and the blends that keep aircraft in view all follow it.
- `scene check` warns when an aircraft a shot frames passes under a
  cockpit picture.
- `camera.Keepout`, `Tracks.keepout`, `Overlay.camera_keepout` and
  `Scene.camera_keepout`.

## 0.7.0

### Added

- Cockpit pictures over the strip (`[overlay.inset]`, off by default): each
  aircraft's view along its nose axis, rendered from the 3D scene without
  its own model, above its panel, with the onboard video's HUD symbols
  (horizon, pitch bars, flight path marker, nose symbol) and its own
  scoring cone as a ring round the nose; 80 degrees across, glass edge and
  a callsign tab. Labels keep off them. Options: `aircraft`, `fov`,
  `symbols` (lean, full, minimal, none), `cone`, `frame` (glass, line).
- `Pen.picture`, `Pen.window` and `Pen.rim` in `hud/draw.py`;
  `dcm_to_quat` in `hud/projection.py`.
- README pictures: `docs/images/pursuit-inset.jpg`, the one-on-one with the
  cockpit pictures on.

## 0.6.1

### Changed

- The win mark (the open point after 0.6.0): a tag says WIN in the SCORE
  value's size in the green of scoring, with the time small after it, and
  keeps its width. `[overlay.label] win = "box"` keeps SCORE boxed in white.
- Plates are frosted glass (`[overlay] plate`, default `glass`): what is
  under them blurred and tinted, rounded corners, a light rim; the coloured
  tabs are cut to the corners and lit from the top. `plate = "flat"` keeps
  the flat plates.
- The marker is four rounded corner brackets that close in on the
  aircraft as the zone takes it (`[overlay.marker] style`, `close_time`);
  `style = "square"` keeps the square.
- One green for scoring: #40C878 for rules, fills and the cone, #80F0AE for
  text on a plate (were three slightly different greens).
- README pictures show the glass plates, the WIN mark and the brackets
  (`docs/images/pursuit-glass*`); the 0.6.0 pictures stay for that release's
  page.

## 0.6.0

### Added

- The head-to-head strip of a pursuit game (`[overlay.strip]`, on by default): a
  panel per aircraft along the bottom of the safe area with speed, height,
  load factor and ANGLE, and range and closing speed between them. Each value is
  in one system with its value in the other small under it (`second`: m/s
  and m under kt and ft by default; a unit the same in both shown once),
  from the measurement. Its plates cut the trails; labels keep off it;
  tempo captions and tape sit above it; on a narrow frame its middle, then
  all of it, is left out. Only with exactly two aircraft.
- The tag (`[overlay.label] style = "tag"`): the callsign in a tab of the
  aircraft's colour and its SCORE time with a thin rule; green while it
  scores, boxed on a win, faint at zero; as wide as the longest SCORE time
  of the flight (it counts on after a win).

### Changed

- A pursuit game's labels are tags and its values are in the strip
  (`style = "auto"`); OPP is no longer shown there, being the opponent's
  SCORE. `style = "block"`, `[overlay.strip] show = false` and
  `range_unit = "m"` put the values back in the blocks (with
  `bar = "state"`, coloured as in 0.5).
- The range is in feet with aviation units (`range_unit = "auto"`, was
  metres), so a frame keeps one system; range and closing speed leave the line
  of sight when the strip shows them (`[overlay.line_of_sight] readout =
  "auto"`).
- The data block's identity bar keeps the aircraft's colour while it scores
  or is scored on (the SCORE and OPP values carry green and amber), so the aircraft
  is known by its colour just then; `[overlay.label] bar = "state"` turns it
  green and amber as in 0.5. The callsign is larger (cap 30 px at 1080
  lines, was 24) and the leader firmer (2.2 px, was 1.5).
- `scripts/measure_blocks.py` counts only what is seen (a block faded out
  at a cut is not drawn; a step counts when the block is at least half
  opaque at both ends), never joins moves across a cut, and reports the
  share of the time a block spends moving.
- A test holds the placement of 0.4 (`correction = "shortest"` and the
  other 0.4 options) to the boxes release 0.4.1 drew for the same synthetic
  game, frozen in `tests/reference/overlay/placement-0.4.1.npz`.
- The GitHub release notes join the changelog's wrapped lines: release
  notes keep every line break, so 0.4.0 to 0.5.0 stood in a narrow column
  (`scripts/release_notes.py`).
- README: the game's pictures show the tags and the strip (new files,
  `docs/images/pursuit-tags*`; the 0.5.0 pictures stay for its PyPI page).

### Fixed

- A block fading at a camera cut no longer leaves a rectangular hole in
  the trails and the line of sight under it: they show through as much as
  the block is gone.
- The cached drawn path of the data blocks is keyed on the aircraft as the
  path samples them (every 1/30 s of video) and on the whole overlay
  configuration, not only on the plan's coarser steps.
- docs/SCENE.md: `max_speed`, `dwell` and keeping clear are aims of the
  drawn path, not guarantees (0.5.0 said "never"); where they give way is
  described.

## 0.5.0

### Pursuit overlay

- Calmer data blocks. A block no longer jumps: before anything is drawn,
  each block's way through the whole file is worked out so that it goes
  round an aircraft, another block or a marker square in time and never
  moves faster than `max_speed` (360 px per second of video at 1080 lines).
  The jumps of 0.4 (up to 485 px in one frame on the game, a block thrown to
  the other side of its aircraft and back) came from a moving block being
  pushed off an aircraft the shortest way in each frame on its own.
- Blocks stay put longer: they rest `dwell` (1 s) after arriving, moving
  costs more (`switch_cost` 400) and moves gather and lose speed.
- At a camera cut a block keeps its place on the screen when it can
  (`cut = "hold"`), else fades out and in (`fade`, 0.2 s); `cut = "fade"`
  and `cut = "jump"` are the other choices.
- New `[overlay.placement]` options `max_speed`, `switch_cost`,
  `correction`, `cut` and `fade`; the placement of 0.4 is
  `correction = "shortest"`, `cut = "jump"`, `max_speed = 0`,
  `switch_cost = 150`, `dwell = 0.2`. `dwell` now counts from a block's
  arrival.
- `scripts/measure_blocks.py` reports, per block, the largest per-frame
  change of its offset, moves per minute, the shortest rest, overlaps and
  flips.

### Removed

What the rename to flight-replay kept for the 0.4 releases is gone.

- The `flight-hud` command is no longer installed; use `flight-replay`.
  Upgrading removes the script, so there is nothing left to print a note:
  a shell then says the command is not found.
- The HUD commands at the top level (`flight-replay frame`, `sheet`, `clip`,
  `sync`, `calibrate`, `check`, `render`, `tiles`, `elements`) no longer
  run. Each exits with code 2 and one line naming its new form, for
  example ``error: frame moved to `flight-replay hud frame` in 0.4.0``.
- `FLIGHT_HUD_DATA` is no longer read. Set alone (without
  `FLIGHT_REPLAY_DATA`), it brings one warning naming `FLIGHT_REPLAY_DATA`,
  and the working files go to the user's cache folder.

### Fixed

- The tests of STEP length units no longer depend on their order. The
  test helper that writes STEP files asked for inches or metres before
  OpenCascade's STEP settings existed in the process, so the first file
  was written in millimetres. `model convert` itself was right: files in
  different units converted one after another in one process keep their
  own unit, report and scale (now tested in every order).

## 0.4.1

No change to the program. The README's moving pictures are animated WebP
(full colour, 1280 px, 24 frames a second) instead of GIF, the pursuit picture
rises to the view from above in one camera move, and the HUD animation is
shown in the page, drawn from the sample log in the repository. Released so
that the project page on PyPI shows them.

## 0.4.0

The first release as **flight-replay**, and the first on PyPI. The project
was called flight-hud before and was tagged 0.1.0 to 0.3.0 in the
repository only; this release continues that version line under the new
name, with the 3D replay scene added. Install with
`pip install flight-replay`, or `flight-replay[scene]` for the 3D scene and
`flight-replay[cad]` for making aircraft meshes from CAD.

### Instrument overlay (`flight-replay hud`)

- Aviation instruments drawn from a PX4 log: pitch ladder and horizon, roll
  scale, speed, altitude and heading tapes, vertical speed, flight path
  marker, flight director, mode annunciator, readouts, strip charts of
  command against response, and a moving map. Every instrument is optional
  in the layout and lists its options with `flight-replay hud elements`;
  new ones can be added as extensions. Built-in layouts `default`,
  `command-chart`, `aoa-chart` and `map`.
- Two unit sets shown together (aviation and metric); commanded values in
  cyan next to the actual ones.
- Preview without footage: single frames, contact sheets and clips over a
  synthetic sky and ground (`hud frame`, `hud sheet`, `hud clip`).
- Over onboard footage: time alignment from the horizon in the picture
  (`hud sync`), camera calibration including fisheye lenses and the
  aircraft mask (`hud calibrate`), check frames (`hud check`) and the
  finished video with sound (`hud render`), on x264 or NVENC.
- Map tiles from documented sources, downloaded once into the cache and
  read offline afterwards (`hud tiles`).

### 3D replay scene (`flight-replay scene`, extra `[scene]`)

- A few aircraft from an ACMI 2.x file, seen from an
  outside camera: aircraft models, trails, ground, sky, haze and ground
  shadows, rendered on the GPU or on a software Vulkan driver.
- One TOML scene file: aircraft, models, colours, display scale,
  environment, camera shots with blends (orbit, fit, chase, fixed, top,
  follow), slow motion and holds.
- A 2D layer in the HUD's style: data blocks pinned to the aircraft, the
  line of sight with range and angles, title and clock; the game's scoring
  rule, with the scoring cone drawn in 3D.
- Tools for directing a clip without watching it: `scene events` (facts of
  the game), `scene check` (warnings about fast blends and lost aircraft)
  and `scene preview` (a captioned contact sheet of the clip).
- Fleet scenes: many simulated flights from track files in local metres
  (NPZ, CSV or a folder), sharing one model, coloured by group or by a
  channel, with legends, counters and panels side by side.
- Aircraft meshes from CAD (STEP) with `flight-replay model` (extra `[cad]`).

### Log tools

- `flight-replay inspect` (what a PX4 log contains, channel by channel),
  `export` (channels sampled at a fixed rate to CSV) and `channels` (every
  channel with its unit and stock PX4 source). Mapping profiles adapt
  custom logs.

### Every command

- A command refuses to write over a file it reads (log, footage, scene
  file, ACMI or track file, model) and an output whose extension does not
  fit what it writes, naming both. Pictures, CSV tables and videos are
  written beside the output and moved into place when complete.
- The clip commands (`hud clip`, `scene clip`) encode with NVENC where one
  test frame encodes with it and with x264 otherwise (`--encoder auto`, the
  default), and print which; `--encoder x264` or `nvenc` chooses.

### Changes from flight-hud 0.3.0

- The command is `flight-replay`; the HUD commands moved under
  `flight-replay hud` (`flight-hud frame` is now `flight-replay hud frame`).
  The old top-level forms and a `flight-hud` command still work, with a
  one-line note naming the new form; they will be removed in a later
  version.
- The working-data folder is named by `FLIGHT_REPLAY_DATA`;
  `FLIGHT_HUD_DATA` is still read when it is not set. Without either, the
  cache is `~/.cache/flight-replay` (it was `~/.cache/flight-hud`; the old
  folder can be deleted).
- The import package is `flight_replay` (HUD element extensions import
  from `flight_replay.hud.elements.base`).
- `hud clip` defaults to `--encoder auto` (it was x264); `hud render`
  still defaults to x264.
- Help is plain text (no boxes), so names in brackets such as `[tracks]`
  show as written.
