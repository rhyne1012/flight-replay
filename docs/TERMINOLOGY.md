# Terminology

`flight-replay` replays recorded or simulated flights. Its second use shows
two aircraft of a *pursuit game*: a simulated exercise in which each
aircraft tries to keep the other inside a cone in front of its nose, and
the time it does so is counted. The words below are the ones used for it in
the code, the documents, the command line and on screen, so that the
project is read as what it is: a replay of flights.

`tests/test_wording.py` fails when a word of the "Not used" column appears
in a tracked text file.

## Terms

| Used | Meaning | Not used |
|---|---|---|
| pursuit game, game | one run of the two aircraft, from start to win or end of data | duel, dogfight, fight, engagement |
| pair | the two aircraft of a game (`[scoring] pair`) | |
| scoring aircraft, scorer | the aircraft that has the other in its zone now | attacker, shooter |
| opponent | the other aircraft of the pair | defender, target, victim |
| aircraft behind, aircraft ahead | position only, whoever scores | attacker, defender |
| scoring cone, zone | the volume in front of the nose in which the opponent counts | |
| scoring time | summed time with the opponent in the zone | time on target |
| scored on | the opponent scores against this aircraft now | hit |
| marker | the brackets drawn round the aircraft being scored on (`[overlay.marker]`) | designator |
| close pass | the range between the two reaches a least value after they closed fast | merge |
| closing speed | rate at which the range falls | closure |
| nose-to-opponent angle | angle between the nose and the line to the opponent | angle off, antenna train angle |
| outside view | the 3D scene seen from a camera that is not on an aircraft | tactical view |
| plane, aircraft | any aircraft model | fighter |
| alternating turns, following from behind | plain descriptions of the motion | scissors, lag or lead pursuit |

On screen: `Score` (own scoring time), `Opp` (the opponent's scoring time),
`Angle` (nose-to-opponent angle), `WIN`; with `[overlay] case = "caps"`,
`SCORE`, `OPP` and `ANGLE`.

In Chinese (`README.zh-TW.md`): 追逐對局, 得分方, 對手, 累積得分時間, 得分錐,
標示框, 近距離交會, 接近速度, 機鼻方向與兩機連線之夾角, 外部視角.

## Words kept

Words with an ordinary engineering meaning stay where they have that
meaning: `target` as what a camera looks at or a value aimed for, a camera
that *aims*, a cache *hit*, tables or parts that are *merged*, the *lock*
file of the environment, *angle of attack*, a *chase* camera, a *shot* of
the camera, *line of sight*, *HUD*.

`ACMI` is the name of the input file format and is not spelled out. Its
header line `FileType=text/acmi/tacview` and its property names
(`LockedTarget`) are fixed by the format and are written as they are.

## Old names

Renamed in the scene file and still read (`scene check` lists the ones a
file uses):

| Old | Now |
|---|---|
| `[overlay.designator]` | `[overlay.marker]` |
| `[overlay.designator] lock` | `[overlay.marker] close_time` |
| `[overlay.label] hit` | `[overlay.label] opponent` |
| `[overlay.label] aim_zero` | `[overlay.label] score_zero` |
| `[cone] state = "lock"` | `[cone] state = "ring"` |

Renamed without an old name: the keys of `scene events --json` (`duel` is
`game`, `time_on_target_s` is `scoring_time_s`, `merges` is `close_passes`,
`closure_peak_ms` and `closure_peak_t` are `closing_peak_ms` and
`closing_peak_t`), the scripts `make_pursuit_acmi.py` and `make_games.py`
(its kinds `follow` and `weave`), and the pictures `docs/images/pursuit-clear*`.
