# Task40: optional gripper opening confirmation (#114)

This is an execution guard, not a trained policy, physical-drop detector, or
guaranteed recovery. Nothing changes unless explicitly enabled. Use the same
threshold across comparison groups, and record the full Action Mux settings.

## Evidence and limitation

The [eval040 trace audit](https://github.com/goudan009/memory_vla/issues/105#issuecomment-8083335745)
matched 10 × 4,857 ticks. Right-gripper post-native-policy `a_vla[22]` matched
the applied journal and motion log to <2e-6. Of 83 nonpositive-to-positive
transitions, 76 lasted one tick and one lasted two. The values already occur
*before* the mux and final limiter, not just in the client log.
The installed order in `inference/server.py` is native policy + temporal
ensemble (TE) → Action Mux → joint-position safety → send; the position
limiter does not edit either normalized gripper channel. These traces do not
isolate the pre-TE head from TE/cache/decode. Nor do they show that every
brief release is unintended or that blocking it prevents a drop. The
[earlier replay](https://github.com/goudan009/memory_vla/pull/112) held a brief
*opening* longer; it did not test this gate, which delays its onset.

## Switch

Pass `{"action_mux":{"enabled":true,"mode":"all_model","thresholds":{"gripper_open_confirm_ticks":3}}}`
in a supported serving request (or use `steady_waist` / `rate_limited_unload`).
Omitted or integer 0 means native passthrough and retains the old settings identity.
Use 2 to reject a one-tick positive pulse; use 3 for one- and two-tick pulses.
Either also delays intentional releases by N−1 acknowledged MODEL opens
when starting from a closed command, absent other active slew constraints.

Each hand is independent. If its last acknowledged command was nonpositive,
keep that exact value until N consecutive post-TE MODEL opens (>0) have each
been applied by the client and acknowledged. A successful websocket send alone
does not advance the streak; a missing, rejected, duplicate, or out-of-order
application ACK leaves mux state uncommitted and blocks the next action on
that connection. A nonpositive command breaks the streak; close commands are
not delayed. No previous command or an already-open command is not treated as
a grasp. No grasp label, force, or simulation truth is used. HUMAN/CODE
ownership and pause bypass the gate. Reset/reanchor and takeover invalidate
prior confirmation. A failed send or application does not consume
confirmation. Existing takeover slew and final URDF safety remain authoritative.
A held output is recorded as effective CODE with its MODEL `a_vla` and a `gripper_open_debounce` receipt;
it does not take control of the hand on later ticks or clear TE.

## Reproduce offline

From repository root, with NumPy and no GPU:

    python -m unittest discover -s tests -p test_gripper_open_debounce.py -v
    python -m unittest discover -s tests -p test_action_mux.py -v

New tests include an observed scene-301 pulse, actual mux/URDF dispatch, and a
failed send. The second command runs the unittest classes in the legacy module;
use pytest there to include its pytest-style integration functions when the
project's CPU pytest/Torch environment is available. No closed-loop outcome is implied.
