# 3D replay scene

The scene renders recorded flights as a video seen from an outside camera:
a few aircraft from an ACMI file (two of them may be the pair of a pursuit
game), or many simulated flights
from track files (a fleet). Built: the scene file, camera shots, several
models, ground shadows, the 2D layer, the scoring cone in 3D, and the fleet
and comparison views. Not built yet: map tiles
and terrain on the ground, control surfaces cut out of a model (the
turning itself is built: `[[models.NAME.moving]]`; see
[ROADMAP.md](ROADMAP.md)). Read together with
[ARCHITECTURE.md](ARCHITECTURE.md); how the scene was built, and the
decisions taken on the way, are in [HISTORY.md](HISTORY.md).

## 1. Goal

Render a recorded flight, or the flights of several aircraft, as a video seen
from an outside camera: aircraft models, their tracks, a simple ground and sky,
and flight information drawn in the same style as the HUD. It replaces a
desktop replay program and a screen recorder with one command that an AI agent
can run on a machine with no display.

What it must do:

1. **Operable by an agent.** Commands and one scene file; no GUI. A single
   frame can be rendered first to check the camera before a clip is made.
2. **Aviation look.** The 2D information uses the HUD's drawing helpers, font
   and colours. The ground, sky and horizon haze use the palettes of the HUD's
   synthetic background.
3. **Any aircraft shape.** A model is a mesh file made once from CAD (STEP)
   or taken as glTF/OBJ/STL. Each aircraft in a scene names its model, colour
   and display scale.
4. **As fast as is reasonable, picture first.** Frames are rendered one by
   one on the GPU and piped to the encoder; rendering time depends on the
   number of frames, not on flight time. Speed is worked on where it costs
   nothing in the picture; a clip is not required to render faster than
   real time, and timings are reported as measured (section "Speed of a
   clip").
5. **Picture in picture.** Each aircraft's cockpit view with HUD symbols
   over its panel of the strip; the cockpit can also fill the frame or
   half of it, with the outside view small or beside it ("Layouts"
   below). An onboard video as the picture is not built yet.

## 2. How it fits the existing design

The HUD is drawn over a background. Until now the background was the onboard
video or the synthetic sky. The scene adds a third background, the 3D view,
and a new kind of camera, one that is not fixed to the aircraft.

```
 .acmi ──> source/acmi ──> one FlightData per aircraft ──┐
 .ulg  ──> source/ulog ──> FlightData ───────────────────┤
                                                         ▼
 scene file ──> aircraft, models, environment, camera, overlays
                         │
          ┌──────────────┴──────────────┐
          ▼                             ▼
   3D layer (GPU)                 2D layer (Skia)
   sky, ground, haze              labels pinned to aircraft
   aircraft, shadows              line of sight, range, angles
   tracks, scoring cones          title, clock
          │                       inset: cockpit HUD
          └──────────────┬──────────────┘
                         ▼
               frame ──> PNG or encoder (x264, NVENC)
```

- **Input.** ACMI 2.2 text is read by `source/acmi.py`
  into one `FlightData` per object, on the same channels as a ULog. The
  simulators that write ACMI need no change. A ULog can feed the scene too,
  once position is mapped.
- **Rule for the two layers.** Things that exist in the air are 3D: aircraft,
  ground, sky, shadows, tracks, scoring cones. Annotations for the reader are
  2D: labels, the line of sight and its box, title, clock. The 3D layer
  reports where each aircraft is on screen; the 2D layer draws next to it, so
  text keeps its size and sharpness at any camera distance.
- **Optional.** The scene needs a GPU library and a mesh loader. They are an
  optional extra (`flight-replay[scene]`); the HUD commands and their tests work
  without it.

## 3. Parts

```
src/flight_replay/
  source/acmi.py         ACMI 2.2 text -> FlightData per object
  source/tracks.py       many flights in local metres (NPZ, CSV, folder)
  scene/
    frames.py            NED <-> world axes, local tangent plane, body axes of a model
    model.py             load a mesh, apply its axes and scale; built-in placeholder
    environment.py       sky dome, ground, haze; palettes from hud/background.py
    shadow.py            the aircraft's shadows on the ground
    track.py             the trail behind an aircraft
    camera.py            camera modes (orbit, fit, chase, fixed, top, follow, world), shots, blends
                         and keeping both shots' aircraft in view during a blend
    shotcheck.py         `scene check` warnings: fast blends, aircraft a shot loses
    events.py            `scene events`: facts of the game for planning shots
    sheet.py             `scene preview`: contact sheet of the clip
    scoring.py           the game's scoring rule and the scene's one scoring
                         timeline (pair, source, scoring time, win), read by
                         the overlay, the cones and `scene events`
    cone.py              scoring cone: the game rule's zone as a translucent
                         volume, nine looks (default rim)
    renderer.py          builds the scene, renders one frame for a time
    clip.py              frame loop and encoder
    tempo.py             slow motion and holds: video time to flight time
    convert.py           STEP -> mesh (optional, needs a CAD kernel)
    config.py            the scene file: check, resolve against the ACMI
    screen.py            aircraft on screen: projected points, size; coverage mask
    overlay/             2D layer: labels, line of sight, title, clock
      measure.py         every quantity shown, measured once over the file
      hold.py            digits held against flicker, at most 4 changes a second
      state.py           readouts and scoring states as shown
      placement.py       where labels and the readout go, planned over the file
      look.py            sizes and colours of each studied variant
      elements.py        drawing of each element through hud/draw.py
      curves.py          two values and their curves ([overlay.curves])
      config.py          the scene file's [overlay] table
      tempo.py           the tempo cue: rate readout, picture treatments, tape, captions
      layer.py           Overlay: all of it over one rendered frame
    fleet/               many flights sharing one model
      config.py          the fleet scene file: [tracks], [fleet], [annotations], [[panel]]
      style.py           colour (group, channel, colormap) and opacity over time
      renderer.py        one picture: instanced aircraft, batched trails, shadows
      annotate.py        title, clock, legend, counters, labels (overlay look)
      compose.py         panels side by side and the 2D layer: the frame
```

Technology: `pygfx` on `wgpu` (Vulkan), rendering to an offscreen canvas. On
the development machine (RTX 3090) a 1920x1080 frame of a simple scene,
including the copy back to memory, takes about 3 ms. If `pygfx` fails a later
requirement, the fallback is `moderngl`; only `renderer.py`, `environment.py`
and `track.py` would change.

Axes: the world is x east, y up, z south (right-handed, y up, the library's
default), with its origin at the scene's reference point on the ground. A
model file keeps its CAD axes; the model entry names which CAD axis points to
the nose and which points up.

## 4. Models, shots and shadows

A model is made once from CAD (STEP) with `flight-replay model convert` and
reused while the file, the options and the converter stay the same. The
scene file (below) names the aircraft, their models, colours and display
scale, the environment, the camera shots over time and the playback speed;
a scene can hold several aircraft and several models. Each aircraft casts a
shadow on the ground ("Shadows" below).

## Scene file

One TOML file describes a scene. Everything is optional except what the
ACMI file cannot supply; `flight-replay scene check FILE` checks it against its
ACMI file and prints what will be rendered (no GPU needed), and
`flight-replay scene frame --scene FILE --at T -o F.png` renders the shot active
at T. Paths are relative to the scene file. What the scene reads from the
ACMI file, and what a simulator should write for it, is in
[ACMI.md](ACMI.md) (a draft proposal).

```toml
input = "game.acmi"            # the ACMI file; the command's ACMI argument overrides it

[output]
size = "1920x1080"
fps = 30
speed = 1.0                    # flight seconds per video second
from = 0.0                     # flight time; default the whole file
to = 12.9
interpolation = "smooth"       # poses between samples: smooth (chosen) | linear

[environment]
palette = "meadow"             # meadow (default), clear, bright, overcast, dusk ... (the HUD background palettes)
ground = 0.0                   # ground level, m AMSL (default: the file's reference, 0)
# haze_distance = 7000.0       # metres over which the ground fades into the haze (default: the palette's)
# cloud_cover = 0.12           # share of the sky with clouds, 0 to 1 (default: the palette's)
# fields = ["#96b278", "#a5be87"]   # field colours of the ground (default: the palette's)
# ground_style = "fields"      # grid (default): metric lines ([environment.grid]) | fields
# runway = { show = true, length = 1500, width = 45, heading = 30 }   # [environment.runway], off by default

[models.plane]               # any number of named models
file = "models/plane.glb"    # omitted: the built-in placeholder (then `span` applies)
nose = "-x"                    # model axes to the nose and to the top
up = "+z"
unit = 1.0                     # metres per file unit (0.001 for millimetres)
scale = 6.0                    # display scale: drawn this many times life size
# origin = [x, y, z]           # model point at the aircraft position, model axes, metres

# [models.plane.view]        # the camera of the aircraft's own picture ([overlay.inset])
# position = [1.9, 0.5, 0.0]   # model axes, metres (default: the origin)
# pitch = -30                  # degrees up from the nose axis (negative: down)
# yaw = 0                      # degrees to the right of the nose axis
# own_model = false            # true: the aircraft's own model stays in its picture
# symbols = "hud"              # over the picture: hud ([overlay.inset] symbols) | viewfinder | none
# fov = 120                    # this camera's own horizontal field of view (default: [overlay.inset] fov)

# [[models.plane.moving]]    # parts of the file that turn with the data (any number)
# parts = ["wing"]             # the file's part names (`scene check` lists them)
# pivot = [0.04, 0.0, 0.0]     # a point on the hinge line, model axes, metres
# axis = [0, 0, 1]             # direction of the hinge line, model axes
# channel = "user.WingAngle"   # what drives it (here the ACMI property WingAngle)
# gain = 1.0                   # degrees per unit of the channel
# offset = 0.0                 # degrees at channel value 0

[aircraft_defaults]            # every object unless its [[aircraft]] entry says otherwise
model = "plane"              # default "placeholder": the built-in shape, 2 m span
trail = 10.0                   # seconds; 0 = none
trail_width = 3.0              # pixels

[[aircraft]]                   # optional; objects not listed use the defaults
object = "101"                 # ACMI id as in the file
name = "A"                     # default: CallSign, Name or id
role = "Policy v2"             # overlay: text after the callsign (default: the file's Pilot)
color = "#2f7bd6"              # or an ACMI colour name; default: the object's Color
# show = false                 # leave the object out

[[shot]]                       # in time order; each runs until the next one's `from`
from = 0.0
camera = "fit"                 # keep the chosen aircraft in frame
aircraft = ["101", "102"]      # default: all
bearing = 200                  # where the camera stands, degrees from north
elevation = 30
margin = 0.25                  # share of the frame kept free around them
fov = 40

[[shot]]
from = 6.0
camera = "orbit"
target = "101"
range = 60
bearing = 200
elevation = 20
turn_rate = 5
# main = "cockpit"             # this shot only: the large picture (scene | cockpit); a change is a cut
blend = 1.0                    # seconds of smooth change from the previous shot (0 = cut)
# blend_keep = true            # during the blend keep both shots' aircraft in view
```

**Motion between samples.** Everything that places an aircraft (the model,
its trail and shadow, the cameras, the cones, the overlay and `scene
events`) reads its pose from one function, `frames.flight_poses`, so they
never disagree. `interpolation = "smooth"` passes a cubic Hermite curve
through the positions (slopes from the file's velocity when it has measured
velocity, else from three-point differences, limited so the curve does not
swing past monotone data) and a cumulative cubic Hermite curve through the
attitudes (Kim, Kim and Shin 1995): both go through every sample exactly
and neither speed nor turn rate jumps at a sample. `linear` (straight lines
and slerp) is kept; its speed and turn rate change in one go at each
sample, which shows as stepping when the video has several frames per
sample (60 fps from 10 Hz data, or slow motion). On 10 Hz synthetic
manoeuvres the smooth curve is 24 to 200 times closer to the truth between
samples; at 60 Hz the two differ by under 2 mm and 0.03 deg
(`scene/poses.py`, `tests/test_poses.py`). Ends and gaps are as with
`linear`: no pose before the first or after the last sample or across a gap
the data does not bridge; bridged gaps and holds are straight.

`[aircraft_defaults]` is a table of its own because TOML cannot make
`aircraft` both a table (`[aircraft.defaults]`) and a list (`[[aircraft]]`).
Without shots the camera is one `orbit` shot; the first shot also covers any
time before its `from`.

**Moving parts.** A model file with several parts (a GLB's nodes) can have
some of them turn: each `[[models.NAME.moving]]` table names the parts that
turn together, the hinge line (a point `pivot` and a direction `axis`, in
the model's own axes and metres, as the file has them) and the channel that
drives it. The angle is `gain` x value + `offset`, in degrees, positive by
the right-hand rule about `axis`; at 0 the parts are where the file has
them. The channel is any channel of the aircraft: a custom ACMI property
`WingAngle` is `user.WingAngle`; the standard `AileronLeft` is
`aileron.left`, a ratio of full travel, so `gain` is the full travel in
degrees. Where the aircraft has no value for the channel the value counts
as 0, so one model can serve aircraft with and without it (`scene check`
says which). A property whose values in the whole file are whole numbers
with at most 16 different values is held, not interpolated ([ACMI.md](ACMI.md)):
write the angles in between for a part that should be seen turning. The
turning parts cast their own ground shadow. The cameras frame the model by
its radius, which holds the parts at any angle, and by its points with the
parts where the file has them. A fleet scene draws the model rigid. Parts
come from the file: `flight-replay model convert` keeps the solids of a
STEP file as parts; a surface that is only a cut line in the CAD model
must be made a part of its own first ([ROADMAP.md](ROADMAP.md)).

**Cameras.** `flight-replay scene cameras` lists the modes and every option
with its help: `orbit` (fixed bearing, height angle and distance about one
aircraft, optional circling), `fit` (keeps chosen aircraft in frame from a
bearing and height angle, distance chosen for the frame's shape and field of
view, padded by each aircraft's drawn size), `chase` (behind and above one
aircraft, turning with its heading or track), `fixed` (stands at a ground
point given in metres north and east of the origin, looks at one aircraft or
the centre of several, optional zoom to keep them in frame, also straight
overhead), `top` (straight down, framed like `fit`; `up` puts north, an aircraft's
heading or track, or a fixed bearing in degrees at the top of the picture)
and `world` (a camera fixed in the world: it looks at a point given in
metres east and north of the origin and above the ground, from a bearing,
height angle and distance, and never moves; a coordinate left out is the
middle of the chosen aircraft's tracks, and with `range` left out the
distance is the nearest that keeps their tracks over `span`, by default
all their data, in frame less `margin`, clear of the overlay's pictures
as `fit` keeps them, worked out once).

```toml
[[shot]]
from = 12.0
camera = "world"               # fixed in the world: an overview that never moves
bearing = 180
elevation = 15
# east = 0, north = 0, height = 100   # the point looked at (default: the middle of the tracks)
# range = 400                  # metres (default: framed on the tracks over span, less margin)
# span = [0.0, 20.0]           # flight seconds the framing covers (default: all the data)
```

Where the ground stops a `fit` camera (a low or negative height angle), the
eye moves out along the ground until the aircraft are in frame less the
margin again. When none of the aircraft a shot frames has a position (a
fleet's aircraft that are not drawn), the shot holds its view of the
nearest time when one has; zoom and framing leave such aircraft out.
Likewise `fit`, `top`, `follow` and `fixed` (and a blend keeping aircraft in
view) leave out an aircraft before its data starts or after it ends while
another they frame still has data, so the camera does not keep looking at
where it was last seen; `scene check` does not count it lost then (since
0.9.0; before, it was held at its last position).
Rendering is
offline, so `fit`, `chase`, `fixed` and `top` look ahead: what they follow
is smoothed by a zero-phase low-pass over `smooth` seconds (a Hann-weighted
mean centred on the frame's time), and a distance or field of view that must
keep aircraft in frame is first raised to its maximum over half a window, so
smoothing never lets them out. Every view depends on the time only: a single
frame equals the clip's frame at that time. The narrowest field of view the
renderer draws is about 1 degree over the mean of the frame's width and
height (1.28 degrees vertical in a 9:16 frame); a narrower one is widened
to it, for the 3D frame and the overlay's projection alike, and both leave
out what is nearer the eye than 0.3 m. A mode is a small class in
`scene/camera.py` registered by name; a new one needs only `view(t, tracks)`
and options with a comment each.

**Blends.** The target moves in a straight line; the eye moves about it in
spherical coordinates (bearing the short way at the blend's start, then
the same way round for the whole blend even when moving shots come to stand
opposite each other; height angle linearly; distance geometrically), so it never passes through the target and stays at
least as high as the lower of the two height angles, and always above the
ground. When both views keep the world's up at the top of the picture the
horizon stays level. A view looking straight down (`top`) has north or a
heading as its up, so it has no look-at singularity; blending into or out of
it rolls the picture about the blend's own line of sight: each view's up is
carried to that line of sight without rolling, and the picture turns from
the one to the other the short way at the blend's start, then the same way
round for the whole blend (like the bearing), so it never flips, even when
the eye passes the compass bearing that a `top` view has as its up and the
roll is half a turn. The way round (bearing and roll) and the move back
that keeps aircraft in view are worked out from the views the frames show,
at their pace, so they follow a circling camera through slow motion and
holds. The pace is smootherstep, which starts and ends without a jolt.

**Keeping the aircraft in view** (`blend_keep`, on by default). Each shot
frames some aircraft: the one an `orbit` or `chase` looks at, the group a
`fit`, `top` or `fixed` keeps in frame. During a blend the union of both
shots' aircraft is kept inside the frame less a margin (the shots' own
`margin`, going from the first's to the second's; 0.25 for modes without
one), and never asked to be in frame more than the shots themselves have
it at that moment (eased between the two), so a blend between two equal
views is that view: one framed
by both shots throughout, one of the first shot only over the first half
of the blend (then it may leave as the view arrives at the second shot),
one of the second shot only from the middle on. Joining or leaving is
gradual: such an aircraft is replaced by a stand-in that moves from the
point looked at out to it as the blend goes on, so the correction grows at
the blend's own pace. Where the plain blend does not show them, the eye
moves back along its line of sight just as far as needed (the field of
view widens only where the ground stops the eye). Moving back just as far
as needed would start and stop at full speed, a jolt as an aircraft reaches
the frame's edge, so the move back is worked out through the whole blend
first, smoothed over a tenth of it each side and eased to nothing at its
ends: it begins a little before it is needed and lets go a little after,
and its speed never steps. The blend still starts
and ends exactly on the two shots' views, without a pop. Keeping can make a
blend move faster; `scene check` reports it.

**Checking the shots.** `flight-replay scene check` warns, without failing,
about:

- blends that move the camera fast: the peak speed of the eye, in viewing
  distances (eye to the point looked at) per second of video, and the peak
  turn of the view, degrees per second of video, both measured with the
  flight time held still so they are what the blend adds. Above 1 distance
  per second or 45 degrees per second (`--max-eye-rate`,
  `--max-turn-rate`) it names the blend length that would stay under both
  (the rates shrink in proportion to the length);
- aircraft a shot frames that leave the picture or are drawn smaller than
  4 pixels (`--min-pixels`), or with cockpit pictures (`[overlay.inset]`)
  reach under one, with the time ranges; checked every 0.05 s of flight
  over the clip.

- blends counted in flight seconds that run through slow motion or a hold
  (their pace changes on the way).

Directing a clip (which camera when, blends, the check and preview loop) is
described for the agent that does it in [DIRECTING.md](DIRECTING.md).

**Slow motion and holds.** Two lists of tables play stretches of the
flight at another rate and freeze chosen moments. Nothing is slowed unless
the scene file says so; which moments, is the directing agent's choice
([DIRECTING.md](DIRECTING.md), "Tempo").

```toml
[[tempo]]
from = 7.2                     # flight seconds: the rate is reached here
to = 7.8                       # and kept until here
rate = 0.25                    # flight seconds per video second, times [output] speed
ease = 0.4                     # flight seconds of change before from and after to
caption = "A scores"           # optional line the overlay shows while it plays

[[hold]]
at = 12.9                      # flight seconds of the frozen moment
hold = 2.0                     # video seconds it stays frozen
ease = 0.0                     # video seconds of slowing to the stop and starting again
orbit = 35                     # camera turn about the point looked at, degrees (+ clockwise)
push = 0.8                     # camera distance at the hold's end, share of the shot's
release = 1.0                  # video seconds the move takes to return after the hold
caption = "A wins"             # optional line the overlay shows during the hold
```

One function, `TimeMap.flight` in `scene/tempo.py`, maps the clip's video
time to flight time, and the frame loop takes every frame from it. The
rate eases along a smootherstep, so neither it nor its first two
derivatives jump; a hold with an `ease` slows to the stop and starts again
on the same curve. The map is monotonic, exact at the clip's ends, and
composed with `[output] speed` (a hold's length stays in video seconds).
`scene check` prints each range and hold with its video length and the
clip's total. Ranges may not overlap with their eases, nor holds with
theirs; the messages name the two. A hold may lie inside a range (or its
ease): the flight slows with the range, stops at the hold's `at` and goes
on at the range's rate. A hold at the clip's `from` or `to` is
inside the clip. Without `[[tempo]]` and `[[hold]]` the clip is made
exactly as before.

Three clocks. *Flight time* is the file's. *Video time* is the clip's.
Inside the program, *pace* is video time measured in flight seconds at
the normal rate (video seconds times `speed`, counted so that it equals
flight time before the first change); frames are addressed by pace. What
runs on which:

| Thing | Clock | Why |
|---|---|---|
| Aircraft, trails (`trail` is flight seconds), shadows, cones and their colour ramp (0.1 to 0.15 s) | flight | facts of the flight; the cone's ramp marks the moment the opponent enters the zone, and slowing it with the flight keeps it in step with the aircraft |
| Scoring states, SCORE and OPP times, the clock | flight | the clock keeps showing flight time, so it visibly runs slow and stops in a hold |
| Camera shots and their smoothing windows | flight | they follow the aircraft |
| Camera blends | flight by default; `blend_clock = "video"` per shot | a blend counted in flight seconds lasts four times longer at 1/4 and stops in a hold; that is right when the blend should stay tied to the game, wrong when it should keep its pace. `scene check` warns about a flight-time blend through slow motion or a hold. Either way a blend must end before the next shot starts (counted in its own clock, with the slow motion and holds between) |
| `orbit` and `follow` `turn_rate` | video by default; `turn_clock = "flight"` | a circling camera keeps circling through slow motion and holds (the classic use), unless told to stop with the flight |
| A hold's `orbit` and `push` | video | they happen while the flight stands still; eased over the hold, back over `release` (a cut after the hold ends the move at once); a hold that starts while the last one's move returns adds its move to it, so the camera goes on from where it is |
| Label and readout moves (`[overlay.placement] dwell`, `ease`, `max_speed`, `fade`) | video | the plan and the drawn path are made on a grid of pace, so a move takes 0.3 s of video in slow motion too, not 1.2 s, and `max_speed` is px per second of video |
| Digits (`digit_rate`) | video | at most 4 changes a second of video; at 1/4 they may change 16 times per flight second, so slowed values read as finely as the data allows |
| The tempo cue and captions | video | they ease in and out with the rate, and fade in a plain freeze over 0.25 s |

`scene frame --at T` keeps addressing flight time (the clip's first frame
at that flight time; at a hold, its first frame); `--video V` picks a frame
by its video time, which reaches the frames inside a hold. One rule gives
every frame its time (`TimeMap` in `scene/tempo.py`): frame k of the clip
is at video time k / fps, its pace is the clip's start plus that times the
speed, rounded to the nanosecond, and its flight time is the map's, also
on the nanosecond (a hold's `at` exactly). `scene clip`, `scene frame`
(`--video`, and `--at` through the clip's frame at that time), `scene
preview` and the frame pool all use it, so a single frame is the clip's
frame bit for bit, at a cut too: a frame meant to be at a cut at 0.8 s is
at 0.8, not at 0.7999999999999999 on the shot before. `scene preview` spreads its panels over the video
(a slowed stretch gets as many panels as it gets video), captions each
panel with its rate (`1/4×`, the eased rate while easing) or `HOLD` and
the seconds held, and draws the ranges (eases shaded) and holds (a
diamond with the length) under the timeline; with `--video`, `--at` and
`--strip` take video seconds. Fleet scenes have no tempo yet.

**How slow motion shows** (`[overlay.tempo]`, options of one element; all
kept): `readout` (the rate next to the clock, in its face: `1/4×`,
`FREEZE` in a hold; in `color`, cyan by default, which nothing else in
the picture uses), `boxed` (and a white box round the clock while
slowed, as a flight display boxes a changed value), `bars` (and thin dark
bars easing in at the top and bottom of the picture), `desaturate` (and
ground and sky lose part of their colour; the aircraft and the overlay
keep theirs), `vignette` (and the corners darken a little), `tape` (and a
time tape at the bottom: flight-second ticks moving past a fixed index at
the pace of the video, spreading apart as the flight slows and standing
still in a hold, while a gap of the hold's length passes the index), or
`none` (captions only). Captions of ranges and holds are centred above the
bottom of the safe area in the clock's face; labels keep off them, off
the readout and off the tape.

The rate's own look is `readout_style` (chosen from sample frames on
2026-12-15, since the thin cyan text was hard to see over the sky; all
kept): `capsule` (the default since 2026-12-24: the rate in white on a
small capsule of the plates' glass beside the clock, the material and the
round ends of the strip's bar; the clock keeps no plate), `tab` (the
default of 0.9.1 to 0.11: the rate dark on a solid tab of `color`, joined
to a glass plate under the clock, as a callsign's tab is joined to its
tag), `text` (the clock's face, as before), `large` (bold, half as big
again, a heavier edge) or `plate` (bold in `color` on a glass plate of its
own). The capsule, tab and plate keep one width for every rate and `FREEZE`, with
the text centred, and ease in and out with the cue.

**Command line over the file.** An option given on the command line wins
over the file, which wins over the built-in default. `--size`, `--fps`,
`--speed`, `--from`, `--to`, `--background`, `--ground` and the ACMI argument
replace their keys. `--model` (with `--nose`, `--up`) gives every aircraft
that mesh; `--scale` sets every model's display scale, `--span` every
placeholder's span, `--trail` every aircraft's trail. `--camera MODE`
replaces the shots with one shot of that mode. The camera options
(`--target`, `--range`, `--bearing`, `--elevation`, `--fov`, `--turn-rate`)
are set in every shot whose mode has them; one that no shot has is an error.
In a fleet scene with panels, both reach a panel's own `[[panel.shot]]`
tables too.

**Runway.** `[environment.runway]` lays a plain flat runway on the ground
(`show = false` by default), in pursuit and fleet scenes. `north` and
`east` place the middle of its near end, in metres from the scene's
reference point (`scene check` gives each aircraft's first position the
same way), and it runs `length` metres from there along `heading`.
`markings` draws edge lines, a centre line and bars at both ends, scaled
with `width`. It is a surface to roll on, not a copy of a real one: no
numbers, lights or slope.

**Ground.** `ground_style = "grid"` (the default since 2026-12-24) is a
surface with metric lines, spaced and coloured by `[environment.grid]`;
`"fields"` is the HUD background's patchwork of fields in the palette's
field colours, without lines. What lies under the grid's lines is its
`fill` (added on 2026-12-21; all kept as options): `fields` (the default:
fields of one to four squares a side in the palette's field colours,
mottled: irregular colours under a regular grid), `plain` (the surface in
`color`), `grass` (`color` mottled), `mown` (mottled, the squares between
minor lines alternately lighter and darker, as a mown lawn; `major` must
hold an even number of them) and `patch` (each square one of a few close
tones of `color`). The default grid has a line of one weight every 20 m
(`minor = 20`, `major = 400`: the tile, with both widths 0.4 and both line
colours the same) and `contrast = 0.6`. Over a fill each line is the colour under it,
darkened or lightened as `minor_color` or `major_color` is against
`color`. `contrast` spreads the colours of `fields` and `patch` about their
mean (1 as given, 0 one colour). `[environment] fields` gives the field
colours in the scene file instead of the palette's; a light set such as
`["#96b278", "#a5be87", "#bec496", "#92ac70", "#b0c696", "#acba84"]` keeps
dark aircraft colours apart from the ground. `haze_distance` and
`cloud_cover` set the haze and clouds over the palette's own. None of
these change the palettes themselves, which the HUD's background shares.

A tile of the grid is `major` metres square and repeats without a seam
(the fields stop at its edge and the mottling repeats whole across it).
Textures are kept in the cache under a key made of every setting they
read and of the code that makes them, so a changed option or version is
made again.

**The default look.** Chosen by the user on 2026-12-24 from the clips of a
pursuit study: the palette `meadow` (the sky of `clear` with few clouds,
`cloud_cover` 0.12, haze 7 km off, and six light field colours that keep
dark aircraft colours apart from the ground) under the grid above. The
look before it is
`palette = "clear"`, `ground_style = "fields"`; the dark grid of 0.10 is
`[environment.grid]` with `minor = 10`, `major = 50`, `color = "#3c4148"`,
`minor_color = "#596069"`, `major_color = "#7b8590"`, `minor_width = 0.15`,
`fill = "plain"`, `contrast = 1.0`. Fleet scenes have the same defaults
since 0.13 (before: `clear`, `fields`, and that dark grid when
`ground_style = "grid"`); see "Fleet" for their look.

**The overlay's look.** Chosen by the user from sample frames and a clip on
2026-12-24, to take away what is not information: text stands on the
picture and colour is kept for what it means. One face, B612, for
everything (the title and the clock too: its digits are of one width);
units in lower case and `Score` (`[overlay] case`); the tag as a small
capsule of the bar's glass with no leader and no tab, stained with the
aircraft's colour at the end beside the aircraft (`[overlay.label]
identity`; the stain is where the aircraft is along the capsule, so it
runs along the glass while the tag passes over or under the aircraft);
the strip as one short bar of glass in the middle with each
end stained with its aircraft's colour, as glass is, under a white
callsign (`[overlay.strip] layout`); the
rate of slow motion on a small capsule of the same glass
(`[overlay.tempo] readout_style`); the cockpit pictures in the bottom
corners beside the bar, each with an edge in the aircraft's colour and no
callsign, which the bar has (`[overlay.inset] name`, `frame`). The symbols of the
onboard HUD in a cockpit picture are an instrument and keep their own
look. The look of 0.11 is every one of these set back, with the defaults
that changed with them (units, the strip's rows, the callsign in the tag,
the trail's style) and the ground of "The default look" above:

```toml
[overlay]
case = "caps"
units = "aviation"
[overlay.title]
font = "BarlowSemiCondensed-Medium.ttf"
subtitle_font = "BarlowSemiCondensed-Medium.ttf"
[overlay.clock]
font = "BarlowSemiCondensed-Medium.ttf"
[overlay.tempo]
readout_style = "tab"
[overlay.label]
backing = "plate"
identity = "tab"
callsign = true
[overlay.strip]
layout = "panels"
rows = ["speed", "height", "g", "off_angle"]
[overlay.inset]
name = "tab"
frame = "glass"
[overlay.trail]
style = "dots"
plates = "cut"
```

**Shadows.** Each aircraft's meshes are drawn again, flattened onto the
ground along the sun direction by a matrix applied after the aircraft's own,
in a dark translucent material, after the ground and before the haze, so a
shadow fades with the fields and never covers an aircraft or the sky. It is
the shadow of the model as drawn (display scale included) under the true
position. A stencil test lets each layer darken a pixel once, so overlapping
parts and crossing shadows keep one tone. With a softness the sun is a disc
and the shadow is drawn in 12 layers spread over it: the edge blurs more the
higher the aircraft. A sun lower than 15 degrees fades the shadows out (none
below 5 degrees); an aircraft below the ground has none. `SceneRenderer`
takes `sun_azimuth` (222 deg) and `sun_elevation` (53.2 deg), which also
light the aircraft, `shadow_strength` (0.65, the share of light taken away;
0 switches shadows off) and `shadow_softness` (0.25 deg, the sun's angular
radius; 0 = hard edge). Library shadow maps were not used: the ground is
unlit, and one shadow camera would have to cover metres of aircraft in a
scene kilometres wide.

## Overlay

The 2D information layer over the rendered frame: labels pinned to the
aircraft, the head-to-head strip along the bottom of a pursuit game, the line of
sight, the title and the clock. The scoring cone in 3D (`scene/cone.py`)
shares its scoring (`scene/scoring.py`, "Scoring" below). Not built yet:
user channels in labels and in the strip.

Drawn when the scene file has an `[overlay]` table (`--no-overlay` leaves it
out); `flight-replay scene overlay` lists every option with its help. All
sizes are pixels of a frame 1080 lines high and scale with the frame.

```toml
[overlay]
units = "metric"               # metric (default): m/s, m; aviation: kt, ft
case = "mixed"                 # mixed (default): m/s, Score | caps: M/S, SCORE
range_unit = "auto"            # range: auto (ft with aviation, m with metric) | m | ft
speed_unit = "auto"            # speed and closing speed: auto (m/s with metric, kt with aviation) | kt | km/h | m/s
digit_rate = 4.0               # digits change at most this often a second
plate = "clear"                # plates: clear (light frosted, chosen) | glass (darker, 0.6.1-0.9) | flat (0.6)

[overlay.title]
text = "Policy v2 vs scripted pilot"   # any language; Chinese uses the bundled Noto Sans TC
subtitle = "Synthetic pursuit game · seed 0"
style = "shadow"               # shadow (chosen) | plate | outline

[overlay.clock]
style = "shadow"               # flight time mm:ss.s, top right, level with the title

[overlay.tempo]                # only drawn in a scene with [[tempo]] or [[hold]]
style = "readout"              # readout | boxed | bars | desaturate | vignette | tape | none
format = "fraction"            # 1/4× or ×0.25
readout_style = "capsule"      # capsule (chosen) | tab | text | large | plate: how the rate stands out
captions = true                # the caption lines of [[tempo]] and [[hold]]

[overlay.label]
style = "auto"                 # auto: tag with the strip, else block | tag | block | outline | chip
rows = ["speed", "height", "g", "off_angle"]   # block and outline: two to a row
speed = "auto"                 # auto: airspeed when the file has it, else ground | air | ground
role = "pilot"                 # after the callsign: pilot | name (the file's Name) | none
score = true                   # SCORE: own scoring time, rule to the winning time
win = "word"                   # tag on a win: word (WIN in green, the time small) | box (as in 0.6)
# callsign = true              # tag: the callsign beside SCORE (default: false where the strip names the aircraft, else true)
backing = "shadow"             # tag with identity leader or tab: text on a soft shadow (default) | plate
identity = "stain"             # tag: the aircraft's colour as a stain on a capsule of glass, no leader (default) | leader (text alone, the leader line in the colour) | tab (a tab of the colour)
score_zero = "faint"           # tag: SCORE at zero faint | hide (left out until it first scores)
size = 1.0                     # the labels at the aircraft, times the style's own size
opponent = true                # block and outline: OPP, the opponent's scoring time
leaders = [70, 110, 150]       # leader lengths placement may use (default: the style's own)
offscreen = "edge"             # aircraft outside the frame: label at the edge | hide

[overlay.strip]                # a pursuit game only: each aircraft's values along the bottom
show = true
layout = "bar"                 # bar: one short bar in the middle (default) | panels: a plate per aircraft at the sides
rows = ["speed", "height"]     # any of speed, height, g, off_angle
range = true                   # range R and closing speed VC between the two panels
second = "auto"                # the other system small under each value: auto | metric | aviation | none

[overlay.curves]               # two named values of one aircraft and their curves (off by default)
show = false
channels = ["alt.agl", "user.Altimeter"]   # any two channels of the file, in one unit
names = ["TRUE HEIGHT", "ALTIMETER"]       # default: the channels' names
# aircraft = "101"             # ACMI id (default: the scene's first aircraft)
colors = ["#ffffff", "#ff9646"]
unit = "m"                     # written after the values
second_unit = "ft"             # each value small in a second unit too (default: none)
second_scale = 3.28084
decimals = 0
# low, high                    # ends of the values' axis (default: from the data)
# zero = 3.0                   # the flight time written as 0 s (default: 0)
# gap = 0.5                    # no curve where samples are further apart than this, s (default: joined)
marks = [{ at = 3.0, text = "climbs" }]    # words on the time axis, shown from their time on
height = 336                   # px at 1080 lines

[overlay.inset]                # each aircraft's own view in a small picture
show = false                   # on: the 3D scene is rendered once more a frame for each picture
place = "panels"               # panels: over the strip's panels (only with the strip; beside the bar with layout = "bar") | corners: the bottom corners, any scene
width = 480.0                  # a corner picture's width, px at 1080 lines
aircraft = "both"              # both | first | second (of the pair)
fov = 80.0                     # horizontal field of view, degrees (16:9: about 51 up and down)
symbols = "lean"               # lean | full | minimal | none (the onboard video's HUD symbols)
cone = true                    # the aircraft's own scoring cone: a ring round the nose
name = "none"                  # the callsign in the corner: none (default) | text (white on a shadow) | tab (on a tab of the colour)
frame = "line"                 # line (the aircraft's colour, default) | glass (the plates' rim)
camera = "above"               # framing keeps the aircraft above the pictures | corners | none
main = "scene"                 # the large picture: scene (outside view) | cockpit
whose = "first"                # first | second (of the pair): whose cockpit is shown large or split
split = false                  # true: outside view left half, cockpit right half, no small pictures
main_symbols = "hud"           # over the large cockpit: hud (onboard HUD, trimmed) | full | lean | minimal | none

[overlay.line_of_sight]
style = "plate"                # the line between the two; R and VC on it where the strip has not
readout = "auto"               # auto: on the line unless the strip shows them | true | false

[overlay.marker]
show = true                    # mark round the aircraft being scored on
style = "brackets"             # brackets (four rounded corners) | square (as in 0.6)
color = "white"                # white | scorer (the colour of the aircraft that scores)
close_time = 0.25              # video s the brackets take to close in when the zone takes it

[overlay.trail]
style = "line"                 # line (default) | dots | ribbon | 3d | none
plates = "under"               # a trail meeting a tag or the strip: under their glass (default) | cut (stops at a rectangle round the block)

[overlay.placement]
dwell = 1.0                    # a block rests at least this long after it arrives
ease = 0.3                     # and eases (at least this long) to a new place
max_speed = 360                # px at 1080 lines per video second, at most
switch_cost = 400              # how much the plan dislikes moving a block
correction = "steady"          # steady (worked out ahead) | shortest (per frame, as in 0.4)
cut = "hold"                   # hold | fade | jump (as in 0.4): a block at a camera cut
fade = 0.2                     # video s of fading out, and again in, at a cut
safe_area = 0.05               # margin kept free at each edge, share of the frame
cache = true                   # keep plans in $FLIGHT_REPLAY_DATA/cache/overlay
```

The game's pair and scoring rule are the scene's `[scoring]` table ("Scoring"
below), shared with the cones and `scene events`. `[overlay] pair` and
`[overlay.scoring]` (`half_angle`, `min_range`, `max_range`, `win_time`,
`source`) are deprecated aliases of `[scoring]`'s keys: they still work, and
must agree with `[scoring]` and `[cone]` where both are set.

**Two values and their curves.** `[overlay.curves]` puts two channels of one
aircraft beside each other on a plate along the bottom: a true value and
what an instrument read, a command and what came of it. A property of the
ACMI file that has no channel of its own is `user.NAME` (docs/ACMI.md). The
values stand at the left, held as the other readouts are; at the right the
curves grow over a time axis that stands still. Nothing later than the
frame is drawn, neither a curve nor a mark. The labels keep off the plate.
It takes the bottom of the frame, so in a pursuit game set
`[overlay.strip] show = false`; it does not go with `[overlay.inset]`.
It needs a wide or square frame: a vertical one is refused.
ACMI joins the samples of a property however far apart they are; where a
value was missing for a while, `gap` leaves the curve open and the value
`--`, to the file's end if no value comes back. A hole shorter than `gap`
stays joined, so set it a little above the spacing of the samples.
`marks.at` is flight time and is not moved by `zero`. Bookmarks of the file
are not drawn by themselves. `examples/scenes/two-values.toml` is a worked example on a synthetic
flight (`scripts/make_two_values_acmi.py`).

**Mounted views.** The picture of `[overlay.inset]` is taken from the
aircraft's position along its nose unless its model has a `[models.NAME.view]`
table: a camera fixed to the model at `position` (model axes), turned `yaw`
to the right and then `pitch` up from the nose axis. A camera under a wing
or on a tail boom, looking down and ahead, shows what leaves the aircraft;
`own_model = true` keeps the aircraft itself in such a picture (it is hidden
otherwise, as from a cockpit). The symbols over the picture are drawn for
the camera's attitude, so the horizon stays true; the nose symbol then marks
the camera's axis, not the nose. For a camera that looks at the ground,
`symbols = "viewfinder"` in the view table draws a camera's marks instead
(a bracket in each corner, a centre cross, and a box in its colour round
each other aircraft in view, also when the aircraft's own model hides it) and `"none"` nothing, for
that aircraft's picture only. `fov` in the view table gives that camera its own
field of view, for a wide camera beside a cockpit view. The same camera
is used when that aircraft's picture is the large one or half the frame
(`main = "cockpit"`, `split`, a shot's `main`). With
`place = "corners"` the pictures need no strip: they sit in the bottom
corners of the safe area, `width` wide, for the scoring pair or, without
one, the scene's first two aircraft (in the order of their ACMI ids), the
first on the left.

**Cockpit pictures.** Chosen from sample frames and a clip on 2026-12-14.
With `[overlay.inset] show = true`, a small picture sits in each bottom
corner of the safe area beside the strip's bar, `width` wide at most (with
`[overlay.strip] layout = "panels"`: just above each
aircraft's panel of the strip, as wide as the panel) and 16:9: the view from
that aircraft's cockpit, rendered from the 3D scene with the aircraft's own
model and shadow hidden. The camera looks along the nose axis (body x) with
the picture's up along body up, so the centre of the picture, where the
nose symbol is, is where the nose points, as on a HUD whose camera is
mounted straight; 80 degrees across shows the ground and sky round the
opponent. Over it are symbols of the onboard video's HUD, drawn by the same
elements with the picture's camera: the horizon, pitch bars every 10
degrees labelled at 20, the flight path marker and the nose symbol. The
numbers stay in the strip (the panel under the picture with
`[overlay.strip] layout = "panels"`; the bar beside it by default). The aircraft's own scoring
cone, seen from its apex, is a ring round the nose: the opponent inside it
is in the zone, and the ring turns to the scoring colour as the cone does.
The picture has the glass plates' rounded corners and, by default, an
edge in the aircraft's colour and no callsign (`frame = "glass"` and
`name = "tab"` give the light rim and the callsign's tab of before
0.12). On a frame too narrow for them beside the bar the pictures sit
above it. The
labels keep off the pictures, and so does the camera's framing
(`camera`, chosen from sample frames and clips on 2026-12-14, below). Each
picture costs a small render of the 3D scene a frame (the README's
directed clip took a tenth longer with both).

**The framing and the pictures.** The cameras that keep aircraft in frame
(`fit`, `top`, `fixed` with `zoom`) and the blends that keep them in view
also keep them from under the pictures, each picture taken with the same
gap the labels keep (`camera.Keepout`, given to the cameras by the
overlay):

- `above` (the default): the aircraft stay above the pictures' top edge
  across the whole width of the frame. `fit` and `top` frame them in the
  band between that line and the top of the frame (less `margin`) and
  move the camera down the picture, without turning it, so the group shows
  in the middle of the band; bearing and height angle stay those of the
  shot, so blends turn as before. The move down the picture shifts a near
  aircraft more than a far one, so the distance is worked out for each
  aircraft's own depth. Where the ground stops a low `fit`, the eye slides
  along it from the same view, without a jump. `fixed` with `zoom` cannot
  move, so it turns to look below the group instead and widens its field
  of view as far as the turned view needs. The picture is in two parts:
  aircraft above, pictures, strip and captions below. Where the pictures
  reach above the middle of the frame (a tall frame), `corners` is used.
- `corners`: the aircraft stay out of the two pictures only and may pass
  between them; the camera moves back (or `fixed` zooms out) just far
  enough when one would go under a picture, so they are drawn smaller at
  such moments.
- `none`: the framing ignores the pictures.

A blend moves the eye back as it does to keep aircraft in frame (above:
keeping them above the line, the point looked at unchanged). `orbit`,
`chase` and `follow` look at one aircraft or the group's middle and do not
change; an opponent they do not frame may pass under a picture, as it may
leave their frame. `scene check` warns when an aircraft a shot frames
reaches under a picture, whatever `camera` says.

**Layouts: the cockpit large, side by side.** Added on 2026-12-15, with
the HUD for the large cockpit chosen from sample frames that day. Three
layouts are offered with the cockpit pictures shown:

- `main = "scene"` (the default): the outside view fills the frame, as
  above.
- `main = "cockpit"`: the cockpit of `whose` fills the frame. Its own model,
  shadow and trail (3D and 2D) are left out; its scoring cone stays a ring
  round the nose. Before and after its data the cockpit holds its first or
  last pose; in a gap in its data the shot's camera shows. The outside view moves into that aircraft's small picture, with the
  tab "3D" and a white line from the aircraft to its opponent where both
  are in it; the shots frame that small picture as they would the frame.
  The opponent's small picture is its cockpit, as before. No line of sight
  is drawn over the large picture.
- `split = true`: the outside view fills the left half, the cockpit of
  `whose` the right half, and the strip, title and clock run across both.
  The small pictures are left out; labels and marks stay in the left half,
  and the shots frame that half (scene check too). It cannot be combined
  with `main = "cockpit"`.

Over the large cockpit, `main_symbols = "hud"` draws the onboard video's
HUD trimmed: pitch ladder, flight path marker, nose symbol, roll scale,
heading tape, and the speed and height tapes, from the values the strip
shows (speed and height as the strip reads them, heading from the nose).
No readouts (the strip has them) and no commands, which the replay file
does not carry. `full`, `lean`, `minimal` and `none` are the sets of the
small pictures.

A shot may set `main` for itself ("scene" or "cockpit"; omitted: the
scene's), so the large picture can swap and swap back. Swapping is a cut:
a shot that changes the large picture must have `blend = 0`, and
`scene check` refuses it otherwise. It needs the cockpit pictures shown and
not `split`, and the small picture of the aircraft whose cockpit goes
large (`aircraft = "both"` or `whose`); with the overlay off (`[overlay]
show = false`, `--no-overlay`) the shots' `main` is left aside and the
outside view shows throughout. `scene check` does not report lost aircraft during a shot with
the cockpit large: its camera then frames the small picture. `scene direct`
plans the outside view only and refuses these layouts.

**Glass and the marker.** Chosen from sample frames on 2026-12-14.
The plates of the tags, the strip, blocks and the range readout are frosted
glass (`[overlay] plate = "glass"`): what is under a plate is blurred and
tinted dark (#0B0F14 at 55 %, so white text keeps its contrast over a bright
sky), its corners are rounded, a soft light falls from its top and a thin rim,
brighter at the top, edges it. The coloured tabs are cut to the rounded
corners and lit from the top as well, so they stay solid in the aircraft's
colour. Since 0.9.1 the default is lighter (`plate = "clear"`, chosen from
sample frames and a clip on 2026-12-15, closer to the frosted materials of
phone interfaces): a lighter tint (#0B0F14 at 30 %), twice the blur (sigma
20 px at 1080 lines), the colour under the plate a little richer
(saturation 1.5), a brighter rim, and a soft dark shadow under the text on
it, which keeps it legible where the plate no longer darkens enough on its
own. `plate = "glass"` keeps the darker glass described above;
`plate = "flat"` keeps the square translucent plates of 0.6. The
marker round the aircraft being scored on is four rounded corner
brackets that leave the aircraft clear (`[overlay.marker] style =
"square"`: the plain square). When the zone takes the aircraft the brackets
come in from further out and fade in, easing to a stop in `close_time` seconds of
video at normal speed (0.25), then hold still. The green of scoring is one
green in two shades: #40C878 for rules, fills and the scoring cone, #80F0AE
for text on a plate.

**Tag and strip (a pursuit game, the default).** Chosen from sample frames on
2026-12-13, and again on 2026-12-24 ("The overlay's look"). The label at
each aircraft is a *tag*: only the aircraft's own scoring
time, "Score", in bold with a thin rule to the winning time, on a small
capsule of the plates' glass that is stained with the aircraft's colour at
the end beside the aircraft, with no leader
(`identity = "leader"`: no capsule, the text on a soft shadow and the
leader in the aircraft's colour; `identity = "tab"`: a tab of the colour
on the leader side, the leader white; with these `backing = "plate"` puts
the text on a plate, as before; the callsign is
written beside it where `callsign` says so, below). It is green
while the aircraft scores and faint at zero. On a win it says WIN in the
SCORE value's size in the same green, with the time small and dim after it
(`win = "box"`: SCORE boxed in white, as in 0.6); the tag is sized for both,
so it keeps its width. Being scored on is not said again: it is the
opponent's SCORE, and the marker shows it on the aircraft. The values are in the
head-to-head *strip* at the bottom of the safe area, one short bar of glass
in the middle (`layout = "panels"`: a plate per aircraft at the sides of
the safe area with a tab of its colour, and the middle on a plate of its
own, as before): a panel per aircraft
(the first of the pair on the left, its callsign on the outer side, where the
bar is stained with its colour) with speed
and height (`[overlay.strip] rows`; load factor `g` and ANGLE `off_angle`
can be added, as before 2026-12-24; speed as `[overlay.label] speed`
chooses), and
range and closing speed in the middle, laid out the same way. Every value is in
one system, as an aircraft HUD keeps one (m/s and m by default, kt and ft
with `units = "aviation"`; `range_unit = "auto"` follows `units`), with its
value in the other system small under it (`[overlay.strip] second`: kt and
ft under metric units, m/s and m under aviation, or none; a unit the same
in both is shown once:
with `speed_unit = "m/s"` under aviation units the speeds have no second
value, under metric units they keep kt; the speed tape of the HUD over a
large cockpit picture follows `speed_unit` too),
worked out from the measurement, not from the rounded first value. Each
value is set like a small table: it and its second value end on one line,
digits under digits, and their units start on one line after it. Each tab
is as wide as the longer callsign and each column as wide as its widest in
the flight (or `--`), so a third digit grows to the left and nothing moves. The strip is smaller than the tags: it is read,
not watched. The tags keep off it, and the tempo captions and tape sit
above it. Where the frame is too narrow, the strip's middle is left out
first (range and closing speed go back on the line of sight), then the whole
strip (and the labels are blocks). `[overlay.label] style = "block"` with
`[overlay.strip] show = false` and `range_unit = "m"` puts the values back
in the blocks; `bar = "state"` as well colours their bars as in 0.5 (the
callsign is larger and the leader firmer since). Without a pursuit game of exactly
two aircraft there is no strip, and labels are blocks.

**Tag and mark options.** Added on 2026-12-21. Where
the strip names the aircraft, the callsign is left out of the tag (the
default since 2026-12-24; `[overlay.label] callsign = true` puts it back,
`false` leaves it out everywhere). With `identity = "tab"` the tag then has a
narrow tab of the aircraft's colour beside its
SCORE time (alone, without a pursuit game, the tab is a small square of the colour);
with `identity = "stain"` or `"leader"` nothing stands for the callsign but the colour of the stain or of the leader,
so with `score_zero = "hide"` or `score = false` as well such a tag has nothing to show and is not drawn.
The others are off by default.
`score_zero = "hide"` leaves the SCORE time out while it is zero and the
aircraft is not scoring, so a tag is the tab alone until its aircraft first
scores (`faint`, the default, shows it quiet). `size` scales the labels at
the aircraft in every style (text, plates, tabs, rules and leader lines;
the leader lengths stay those of `leaders`). `[overlay.marker] color =
"scorer"` draws the mark round the aircraft being scored on in the colour
of the aircraft that scores, with its dark outline, instead of white.

**Data block.** Callsign and role; speed and height, load factor and
off-nose angle ("ANGLE": the angle between the nose and the line to the
opponent, 0 = dead ahead); then a state
row only while there is something to show. SCORE is the aircraft's own
scoring time with a rule to the winning time; it turns green while scoring and
gets a white box on a win. OPP is the time accumulated *against* it (the
opponent's scoring time), smaller, beside SCORE on the same line: amber
while it grows, white once it stops. The identity bar on the leader side keeps the
aircraft's colour (`bar = "identity"`, the default), so the aircraft is
known by its colour just when it scores or is scored on; the SCORE and OPP values
carry green and amber. With `bar = "state"` (as in 0.5) the bar turns green
while it scores, amber while it is scored on, and splits (green over amber)
when both happen at once; the row text repeats the state, so colour is not
the only cue. Each readout has a fixed
width (its widest value in the file), so blocks keep their size.

**Digits.** Values are rounded to their step (1 kt, 5 ft, 0.1 G, 1 deg, 1
m), changed at most 4 times a second on ticks of the video's pace (in slow
motion they keep their pace, each reading the flight at it), each tick
reading the value half a tick ahead; a value only moves when it is 0.6
step away from what is shown, and in steps twice as coarse while it moves
faster than 4 steps a second. Scoring time counts in tenths, rounded down.
Load factor is measured from the track (local quadratic fit over 0.8 s) and
shown as `--` within 0.4 s of the ends of the data and across gaps.

**File values first.** Where the ACMI file carries a quantity for an
aircraft, the overlay shows the file's value instead of computing it: load
factor from `VerticalGForce` or the custom `Nz`, `G` or `LoadFactor`;
height from `AGL` or the custom `AglFt`; speed from `IAS`, `CAS`, `TAS` or
the custom `Kts` (with `[overlay.label] speed = "auto"` or `"air"`; `"ground"`
keeps the speed over the ground). Throttle (`Throttle`), flaps and the
control surfaces (`AileronLeft`, `AileronRight`, `Elevator`, `Rudder`) are
read into the measurement too, for elements to come. `scene check` and
`scene events` print, per aircraft, where each shown quantity comes from.
The input contract, with what is computed when a property is missing and
how good that is, is [ACMI.md](ACMI.md) (a draft).

**Placement.** Planned offline over the whole file (not only the clip), so a
frame depends on its time alone and `scene frame --at T` is the clip's frame
at T. Planning works in reference pixels of a frame 1080 lines high (the
output's aspect), so a preview sheet and the clip share one plan. Every
0.1 s each label has 30 candidate places (10 directions round its aircraft
times 3 leader lengths); each is scored for covering an aircraft, a
marker square, the line of sight, the other label, the readout, the
title and clock, the safe area, the last 2 s of trail, and for taste
(behind the motion, away from the opponent). Covering an aircraft, a
marker square, the title or clock, another label or the readout, or
leaving the safe area, and a label at rest on the line of sight, cost far
more than anything else: they are faults, chosen only where there is no
other place. A Viterbi pass picks the cheapest sequence; moving costs
`switch_cost`, more for a longer turn, for the distance the box travels and
for whatever the label would sweep over on its way. A stay shorter than
`dwell` plus the move out of it is merged into a neighbour (unless both
neighbours are faults there), so a block rests `dwell` after it arrives. A
move eases over at least `ease`, longer for a long turn or a change of side,
and long enough never to pass `max_speed`: it gathers speed over 0.3 s,
cruises and slows again, ending when the new place becomes the better one;
labels orbit round their aircraft rather than cut across it. The readout is planned the same way
along the visible part of the line between the aircraft. Two rounds let
labels and readout see each other's eased positions; then every move is
checked four times per step against everything as it is drawn, and a move
passing over something is made dearer and planned again (up to 10 times).
A camera cut (a shot without blend) lets everything move at once, and the
first frame after it is planned like any other. A label passing from one
side of the line of sight to the other has to cross it; it does so only
while moving.

What the plan cannot avoid between its steps is worked out next, also
before anything is drawn (`correction = "steady"`, the default): for each
block, every 1/30 s of video, a shortest-path search over a grid of offsets
from where the block hangs finds its way for the whole file. It pays for
being away from the planned place and for moving, and far more for covering
an aircraft, another block, a marker square, the title or clock or (a
label) the line of sight, or for leaving the safe area. It moves at most one
cell a step, a cell being what `max_speed` covers in 1/30 s; knowing what comes, it sets off in time to go
round an aircraft instead of being pushed off it at the last moment. The
way is smoothed so the block eases from cell to cell. Blocks are worked out
in turn, twice round, each seeing where the others are drawn. A frame then
takes the block's offset at its time (linear between steps): the drawn
position is continuous in video time except at a cut, and no block changes
side from one frame to the next.

These are aims, not guarantees. The smoothing, the exact hold at a cut and
keeping a box inside the safe area act after the search: a block held at
the frame's edge while its aircraft comes in stays still on the screen, but
its offset from the aircraft then changes faster than `max_speed`. Where
the only alternative is worse, a block may also rest less than `dwell`, or
touch something for a frame or two. `scripts/measure_blocks.py` reports
all of these for a scene.

At a camera cut, `cut = "hold"` (the default) keeps a block where it was on
the screen when that place is clear in the new shot and not far from where
the block belongs there; it then glides to its place. A block that cannot
hold fades out over `fade` before the cut and in at its new place after it,
as every block does with `cut = "fade"`; `cut = "jump"` puts it at its new
place at once. Hold was chosen after looking at the cuts of the real game:
a block that keeps its place across a cut gives the eye something to hold
on to while the picture changes, and the blocks that cannot hold fade
instead of blinking to the other side of the screen.

`correction = "shortest"` is the correction of 0.4: when each frame is
drawn, each box moves the least distance that puts it inside the safe area
and off the title and clock (always), clear of the other boxes, and off the
marker squares, the aircraft and (at rest) the line of sight as far as
those allow. It can throw a block to the other side of an aircraft from
one frame to the next. The placement of 0.4 is one table away:

```toml
[overlay.placement]
correction = "shortest"
cut = "jump"
max_speed = 0
switch_cost = 150
dwell = 0.2
```

Either way the leader is drawn to the box where it is.

**Leaders.** A leader runs from the aircraft towards the point of its
block's border nearest to the aircraft and ends there, so it never crosses
its own plate or text; it starts just outside the drawn aircraft, or on the
border of the marker square when one is drawn round it. Off screen it
runs from the nearest point of the frame's edge the same way. Planning
costs what each leader crosses (another leader, block, aircraft or the
readout) along the leader as drawn; its preference for short leaders is
the block's distance from its aircraft, which the attachment leaves as it
is. The synthetic
test `test_leaders_keep_off_the_blocks_through_cuts_and_blends` checks
every frame of a clip with cuts and blends, for each label style. On the two real pursuit games this
moves a box in a few frames by a few pixels; in the synthetic tests
(`test_placement_keeps_clear*`, every 1/120 s, with cuts and blends between
`fit`, `chase` and `top`) no fault is left.

**Off-screen aircraft.** An aircraft in front of the camera whose reference
point is outside the frame keeps its label with `offscreen = "edge"` (the
default): the leader starts at the nearest point of the frame's edge,
pointing to where the aircraft left, and the label is placed inside the
safe area like any other. This keeps the opponent's label (its SCORE time in
a tag, its numbers and OPP time in a block) on screen through a chase shot without a label popping in and out at
the frame's edge. `offscreen = "hide"` leaves the label out instead. An
aircraft behind the camera never has a label.

**Plan cache.** With `cache = true` the plan is kept in
`$FLIGHT_REPLAY_DATA/cache/overlay` (else the user's cache folder), keyed by a
hash of everything it depends on: the projected geometry on the planning
grid, the label sizes, the placement options and the planner's own source
(the drawn path of `correction = "steady"` is kept with the plan).
A `scene frame`, `scene preview` or `scene clip` of the same scene after
the first then skips planning. The files are small and can be deleted.

**Trails.** The 2D trails (dots once a second, line, ribbon) are drawn on a
layer under the aircraft: the renderer's coverage pass (the aircraft meshes
alone, rendered with the same camera) cuts them where an aircraft covers
them. Where a trail meets a tag or the strip it runs under their glass,
which blurs it (`[overlay.trail] plates = "under"`, chosen 2026-12-24: a
cut round a capsule showed as a rectangle). Everything else cuts it at a
rectangle 6 px larger than itself: a tag or strip without glass (text on
a shadow, a flat plate), a data block (the label where there is no
strip), the readout on the line of sight, the title, the
clock, the cockpit pictures and the other fixed blocks; `plates = "cut"`
makes the tags and the strip cut it too. Style `3d` keeps the renderer's ribbon trail
instead; the others switch it off.

**From the renderer.** `SceneRenderer.projector` gives each aircraft's
screen position, depth, projected outline points and the projected radius of
its model (the marker's size); `SceneRenderer.coverage()` returns the
coverage of the last frame. Measured on an RTX 3090 at 1920x1080 on the
12.9 s game: planning about 0.5 s once per scene idle, 1 s loaded (the
projected geometry; the plan itself comes from the cache after the first
run, 1 to 3 s without), coverage pass about 1 ms and overlay drawing 8 to
17 ms a frame (more with long trails over much of the frame).

**Speed of a clip.** On an RTX 3090 at 1920x1080 (the 12.9 s game, two
models of 150 000 triangles, shadows, cones, overlay with dot trails) one
process spends about 22 ms a frame on an idle machine and 39 ms with 11 of
14 cores busy with other work, nearly all of it Python on one core while
the GPU waits: the scene update (poses, camera, cones, shadows) about
3.5 ms, pygfx's draw calls about 3 ms, the overlay about 8 ms (3.5 ms
worked out while the GPU renders, 4.5 ms painted after; trails about 3 ms
of it) and piping the frame to ffmpeg about 3.5 ms, done from a thread of
its own. The frame is read straight from the GPU into the caller's array
(`scene/readback.py`); the copy is queued as soon as the frame is drawn, so
the overlay's work overlaps the GPU's. The trail layer is made once and
only the tiles the aircraft cover pass through it. `scripts/bench_scene.py`
prints this table for the synthetic pursuit game (or any scene file) and times
whole clips with `--jobs`.

Since a frame depends on its time alone, `scene clip` makes frames in
`--jobs` processes side by side (default 4, fewer on a small machine), each
with its own renderer and overlay, the plan made once and sent to each; the
frames are written into shared memory and encoded in order, and are the
same as those of `--jobs 1` (`test_frame_pool_gives_the_frames_of_one_process`).
Each process starts a renderer and compiles its shaders (2 to 5 s, once)
and takes about 0.5 GB of GPU memory. The 12.9 s game took, wall time with
start-up: on an idle machine 11.3 s with one process, 9.6 s with two and
10.1 s with four; with 11 of 14 cores busy (load average 10 to 14) 20.5 s,
17.9 s, 18.1 s (three) and 18.8 s (four). Start-up (about 3 s idle, 7 s
loaded) and the ffmpeg pipe (about 5 ms a frame) set the floor, so more
processes gain little; on a busy machine use 1 or 2 (see DIRECTING, "Know
the machine"). `scene clip` prints the jobs, the load and the free GPU
memory at its start, with a hint when the machine looks crowded, and the
encoder: by default (`--encoder auto`) NVENC where one test frame encodes
with it, else x264 with the reason, as `hud clip` does.

**Fonts.** B612 (labels, and since 2026-12-24 the title and clock too),
Barlow Semi Condensed Medium (the title and clock of the shadow style before
that; `[overlay.title] font`) and a subset of Noto Sans TC Medium (the Big5 common
characters, for Chinese titles; 1.9 MB, made by
`scripts/subset_cjk_font.py`), all under the SIL Open Font License, in
`hud/fonts/`.

## Fleet

A scene file with a `[tracks]` table is a fleet scene: many flights from a
track file in local metres ([TRACKS.md](TRACKS.md)) instead of an ACMI
game. `scene frame` (`--at` and `--video`), `clip`, `preview` (with
`--at`, `--strip` and `--video`) and `check` take it as they take a pursuit game
scene (`preview` without the game's event marks); `scene events` is for
pursuit games and says so; `flight-replay scene fleet` lists every table and
option. The game's tables that a fleet uses are the same: `[output]`,
`[environment]`, `[models.NAME]` and `[[shot]]`. A fleet plays at one
speed (`[output] speed`): `[[tempo]]` and `[[hold]]` are refused in a fleet
scene, so its video time is its flight time over the speed, and a shot's
`blend_clock = "video"` and `turn_clock = "video"` are kept by telling them
in flight seconds (two video seconds of blend at speed 2 are four flight
seconds).
The code is `scene/fleet/` (`config.py` the file, `style.py` colours and
opacity, `renderer.py` one picture, `annotate.py` the 2D layer,
`compose.py` panels and frame) and `source/tracks.py`.

Not built yet: a "ghost" run drawn half transparent next to a solid one in
the same picture (possible today only as two groups with their own opacity
in one track file), values that belong to the whole scene rather than to a
flight, and labels for every flight.

**The fleet's look.** Chosen by the user on 2026-12-25 from frames and
clips, to make a fleet scene one picture with a pursuit scene: the same
ground and sky (`meadow` under the even grid), the colour map
`blue-orange` (the two aircraft colours of a pursuit scene; green to red
did not stand out from the meadow, and blue and orange stay apart for
colour-blind eyes), title and clock in B612, and the data on the overlay's
clear glass (`[annotations] plate`): counters and the lane strip as
capsules with thin rules for bars, the legend on a rounded plate, a label
as a small capsule stained with its flight's colour and no leader. The
look before 0.13 is every one of these set back (`ground_style` as the
scene had it: `"fields"` was the default then, `"grid"` the dark surface
below):

```toml
[environment]
palette = "clear"
ground_style = "fields"        # or "grid"

[environment.grid]             # the dark test-range surface
minor = 10
major = 50
color = "#3c4148"
minor_color = "#596069"
major_color = "#7b8590"
minor_width = 0.15
fill = "plain"
contrast = 1.0

[fleet.color]
colormap = "trim"              # green, yellow, red

[annotations]
plate = "flat"

[annotations.title]
font = "BarlowSemiCondensed-Medium.ttf"
subtitle_font = "BarlowSemiCondensed-Medium.ttf"

[[annotations.counter]]        # in each counter
color = "#22d65a"
```

An annotated example (the synthetic fleet of `scripts/make_fleet.py`):

```toml
[tracks]
file = "synthetic.npz"         # NPZ, CSV or a folder, relative to this file
# columns = { north = "x", up = "z" }   # the file's names for the canonical ones
# axes = "ned"                 # x, y, z convention: ned, enu, nwu
# angles = "rad"               # roll, pitch, yaw in rad or deg
# origin = [0, 0, 0]           # file point (north, east, up) at the scene origin

[tracks.layout]                # flights side by side instead of where the file puts them
mode = "grid"                  # none, grid (rows across north), lanes (one per value of lane_by)
columns = 10                   # grid: flights per row
spacing = [7.0, 4.5]           # metres between rows (north) and columns (east)
order = "shuffle"              # file, shuffle (seed), or a metadata field to sort by
# lane_by = "group"            # lanes: the metadata field
# frame_speed = "speed"        # each flight in a frame moving at its own speed (metadata, m/s)

[output]
size = "1920x1080"
to = 9.0                       # scene seconds from the file's first sample

[environment]
# palette = "meadow"           # as a pursuit scene: meadow under an even grid by default
# ground_style = "grid"         # grid (default) or fields
# grid = { minor = 20, fill = "fields" }   # [environment.grid]: spacing, colours, widths, fill

[models.plane]                 # one model shared by every flight
file = "plane.glb"             # none: the built-in placeholder
nose = "-x"
up = "+z"

[fleet]
model = "plane"
triangles = 20000              # a bigger model is simplified to this for the fleet
shadows = true                 # instanced ground shadows; false for big fleets far away

[fleet.color]
by = "channel"                 # group, channel, field, flight, fixed
channel = "score"
colormap = "blue-orange"       # the default; trim (green, yellow, red), viridis, cividis,
                               # coolwarm, grey or a list of colours
range = [1.0, 3.0]             # values at the two ends (default: 2nd-98th percentile)
over = "time"                  # time (follows the value) or peak, final, mean (one per flight)

[fleet.show]
lost = "lost"                  # channel above 0.5: lost from then on
after_lost = "keep"            # keep, fade or hide
below_ground = "hide"          # a lost aircraft vanishes through the ground
after_end = "fade"             # when a flight's data ends: hold, fade, hide
highlight = ["A12"]            # drawn fully and labelled; the others at `dim`
dim = 0.25

[fleet.trail]
length = 0.6                   # seconds
style = "line"                 # line (pixels) or ribbon (a band along the wings: shows bank)
width = 3.0
color = "current"              # current or history (each point in the colour it had)

[annotations]
plate = "clear"                # clear or glass (capsules of frosted glass), flat (square plates)

[annotations.title]            # the pursuit overlay's look: no plate, soft shadow, B612
text = "60 runs, one release point"
subtitle = "Controllers A and B"
lines = ["colour: blue near trim, orange far from it"]

[annotations.clock]
time = "scene"                 # or file: the file's own times, negative before its zero

[annotations.legend]
position = "bottom-left"       # the colour scale or the group colours, on a plate
low = "near trim"              # optional words at the scale's ends: which end is good
high = "diverging"             # (default: the values alone)

[[annotations.counter]]        # "near trim  48 / 60" with a bar, top right
label = "near trim"
channel = "score"
below = 1.0
among = "selected"             # every flight of the groups drawn, also off screen (a lost
                               # one counts against the total); shown: only those on screen

[[annotations.counter]]        # one bar per value of a metadata field, along the bottom
label = "near trim"
channel = "score"
below = 1.0
of = "group"
by = "group"

[[shot]]
camera = "follow"              # the group's middle at a fixed distance
range = 34
bearing = 121                  # from north; bearing_from = "track" for from behind
elevation = 8
offset = [4.0, -2.0, -1.0]     # point looked at: ahead, right, up of the middle
smooth = 1.0
```

**Comparison.** `[[panel]]` entries put panels side by side at one time,
each a copy of the scene with its own keys merged over it (`tracks`,
`fleet`, `annotations` key by key; its own `shot` list), and a caption:

```toml
[[panel]]
caption = "by hand"

[[panel]]
caption = "trained policy"
tracks = { columns = { north = "final_x", up = "final_z", pitch = "final_pitch" } }
fleet = { color = { channel = "final_score" }, show = { lost = "final_crashed" } }
annotations = { counter = [{ label = "near trim", channel = "final_score", below = 1.0 }] }

[comparison]
gap = 6                        # px at 1080 lines
```

Every `[fleet]` key works per panel, `model` and `triangles` too (each
panel draws its own model). Each panel's shots must fit the tracks as a
game's do (each starts before the end, the first does not blend, no blend
is longer than its shot). `scene check` checks each panel's shots on its
own flights at the panel's own shape, and finds a counter's channel or
`by` field missing from the track file when the scene is loaded. One title
and clock serve the frame; counters and labels are per panel.
Panels that colour the same channel (or field) the same way through an
automatic range share one range, taken from all of them, so a colour means
one value in every one of those panels; panels with their own `range` or
another colouring keep theirs and do not stop the others sharing. One legend serves the frame when the panels'
legends say the same (scale and ends, or group colours); otherwise each
panel gets its own legend, in the same corner of that panel. Give the
panels one `range` to compare different channels on one scale.

**Cameras.** Every game camera works on a fleet; the flights are its
subjects by id, and `[[reference]]` entries add paths a shot can name
without drawing them (`key`, and `flight` = a flight of the file, or a
straight `start` and `velocity`). Two options serve groups: `share` (a
percentile of the group sets the distance of `fit` and the other framing
cameras, so one stray flight does not) and `centre` (`box`, `median`,
`mean`); `follow` keeps a fixed distance and direction from the middle of
the drawn flights, or of the aircraft or reference named in `aircraft`.
Hidden flights (before their data, faded, lost and hidden, below the ground,
invisible by their channel) are not framed: cameras read the flights from
the renderer's own sampler at the frame's time, so they frame exactly what
is drawn then.

**How many aircraft.** The aircraft are instanced (pygfx `InstancedMesh`:
one draw call for many copies, each with its own matrix). The library has
no per-copy colour, so the aircraft are sorted into bins of equal colour and
opacity (64 steps per colour channel, opacity in steps of 0.05), one
instanced mesh per bin, taken from a pool that is reused every frame (a new
material would compile a new pipeline). Trails are one line (NaN between
flights) or one ribbon mesh; shadows are one instanced mesh per shadow
layer. A model with more triangles than `[fleet] triangles` is simplified by
vertex clustering. `scripts/bench_fleet.py` measures frame time against the
number of aircraft.

## Scoring

One table of the scene file sets the game's scoring for everything that
shows it: the overlay (SCORE, OPP, the bar colours, the marker), the
cones and `scene events` (and `scene check`, which prints it).

```toml
[scoring]
half_angle = 10.0      # the zone: within this of the nose, degrees (strictly less)
min_range = 20.0       # and from this range, m (inclusive)
max_range = 40.0       # to this one, m (inclusive)
win_time = 1.0         # summed scoring time that wins, s
caps = "sphere"        # ends of the zone: sphere (straight-line range, the referee's)
                       # or flat (distance along the nose axis, end discs)
source = "auto"        # auto: the file's user.Scoring and user.ScoreTime when both
                       # aircraft have them, else computed; file; computed
# pair = ["101", "102"]  # the game's two aircraft (default: the first two shown)
```

The scene resolves this once into one scoring timeline
(`scene/scoring.py`): the pair, where scoring comes from, whether each one
scores and its summed scoring time on a 0.05 s grid that ends exactly at
the end of the recording, and when each one wins (found inside a grid step;
a summed time within 1 ms of `win_time` has won). The overlay, the cones
and `scene events` all read that timeline, so they cannot disagree; a cone
only smooths how a change of state looks. Computed scoring counts each grid
step that starts in the zone for its own length, so the scoring time
never runs past the end of the recording. Aircraft outside the pair never
score; their cones stay idle.

Deprecated: the same keys in `[cone]` (`half_angle`, `min_range`,
`max_range`, `win_time`, `caps`) and in `[overlay]` (`pair`) and
`[overlay.scoring]` (the rule and `source`) still work as aliases. A key
set in more than one place must have the same value everywhere, else the
scene file is refused with both places named. `scene check` lists the
deprecated keys a file uses. `--no-overlay` hides the overlay but keeps its
scoring keys. With cones the half angle must be under 60 degrees and
`min_range` above 0.

## Scoring cone and sun

Two more tables of the scene file:

```toml
[cone]                 # absent: no cones
look = "rim"           # how the zone is drawn: veil, tinted, mist, outline, rim,
                       # haze, capped, contour, sheath (scene/cone.py LOOKS)
state = "deepen"       # how scoring shows: green, deepen, fill, ring (STATES)

[environment]
sun_azimuth = 222.0    # degrees from north
sun_elevation = 53.2   # degrees above the horizon
shadow = 0.65          # light a ground shadow takes away; 0 switches shadows off
shadow_softness = 0.25 # the sun's angular radius, degrees; 0 gives a hard edge
```

Each aircraft gets one cone: the zone of `[scoring]` in front of its nose
where its opponent (the other aircraft of `[scoring] pair`) must be for it to
score. How the scoring state shows on the look is the
`state`; in every state the far ring stays steady white after a win, and
nothing flashes:

- `green`: the look's colours, turning green while scoring (the first
  treatment).
- `deepen`: the owner's colour, lifted until it reads on dark fields (a
  dark blue such as #0072B2 becomes a lighter blue of the same hue). Idle,
  the zone is a pale tint at a third of the look's density, so it stays
  quiet; scoring, it turns into the full colour at about four times that
  density, over 0.35 s.
- `fill`: as `deepen`, and the summed scoring time, as a share of
  `win_time`, fills the zone from the 20 m end towards the 40 m end in the
  full colour, behind a thin ring at the front. The cone is the gauge: full
  at the win. The score does not go down, so the fill stays where it is
  while not scoring, at idle weight.
- `ring`: as `deepen`, and while scoring a thin ring in the owner's colour
  at the opponent's current range, sliding along the zone with it.

In the owner-colour states the half of the zone between the eye and the
middle of each view ray is drawn at an eighth of the density of the other
half. An aircraft inside is seen through that near half only, so it keeps
most of its own colour (a vermillion aircraft inside a blue zone stays
vermillion), while the far wall still shows the zone's shape.

The zone and the state come from `[scoring]` ("Scoring" above).

## 5. Rules carried over

- No real positions in the repository. Tests and documentation images use
  synthetic tracks and the built-in placeholder model. Aircraft models made
  from proprietary CAD stay in `$FLIGHT_REPLAY_DATA/models/` (without the
  variable, `~/.cache/flight-replay/models/`, or
  `$XDG_CACHE_HOME/flight-replay/models/`).
- Everything the 2D layer draws goes through `hud/draw.py`.
- Every overlay and environment variant is optional and selectable.

## 6. Open points

- Whether the encoder should read frames straight from the GPU. Only worth
  doing if the copy to memory turns out to limit speed.

## 7. Moving to a newer graphics library

`pygfx` and `wgpu` release often and change how things are drawn, so
`pyproject.toml` holds them to one release line. The reference set
`tests/test_scene_reference.py` (images in `tests/reference/scene/`) says
in one run whether the scene still comes out the same: aircraft attitude
from several sides, sky, ground and haze in every palette, from high up and
from near the ground, two aircraft with trails, and a portrait frame.

1. Raise the bounds of `pygfx`, `wgpu` and, if needed, `rendercanvas` in
   `pyproject.toml`, then run `uv lock` and `uv sync`.
2. Run the whole test suite, the reference set included:
   `uv run pytest`. The reference set runs on any adapter; to choose one,
   set `WGPUPY_WGPU_ADAPTER_NAME` to part of its name (`NVIDIA`,
   `llvmpipe`).
3. If a shot fails, look at `build/reference-diff/scene-<shot>.png`
   (expected | actual | changed squares in red) and read the library's
   change log until the difference is explained.
4. Only when the change is understood and wanted, regenerate the references
   on the NVIDIA GPU, look at every new image, and commit them together with
   the new bounds and lock file:
   `FLIGHT_REPLAY_UPDATE_REFERENCE=1 WGPUPY_WGPU_ADAPTER_NAME=NVIDIA uv run pytest tests/test_scene_reference.py`.
   A change that is not wanted is fixed in the scene code, or the old
   bounds stay.

The comparison averages colours over 8 px and 32 px squares and over the
whole frame, so the differences between GPUs (edge anti-aliasing, the
mipmap level of the far ground, rounding) pass, while a moved camera or
aircraft, another colour, haze or texture fails. The tolerances and the
measurements behind them are at the top of the test file. CI renders the set
on Mesa's software Vulkan driver (llvmpipe), which also tells whether a new
release still runs without a GPU.
