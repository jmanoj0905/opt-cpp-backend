# Unit tests for step_limits. Run under Python 3: python3 test_step_limits.py
# (step_limits itself is Python 2/3 compatible so vg_to_opt_trace.py can import
# it in-container under Python 2.)
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from step_limits import apply_step_limits, drop_entry_duplicates, fix_call_frames, fix_precall_lines, fingerprint


def pt(line, locals_=None, glob=None, heap=None, stdout="", event="step_line"):
    return {
        "line": line,
        "event": event,
        "stdout": stdout,
        "stack_to_render": [
            {"frame_id": "0xFF", "encoded_locals": locals_ or {}}
        ],
        "globals": glob or {},
        "heap": heap or {},
    }


def test_empty_list_returned_as_is():
    assert apply_step_limits([], False) == []


def test_terminating_trace_is_unchanged():
    pts = [pt(1, {"i": 0}), pt(2, {"i": 1})]
    pts[-1]["event"] = "return"
    out = apply_step_limits(pts, False)
    assert len(out) == 2
    assert out[-1]["event"] == "return"
    assert out[-1].get("exception_msg", "") == ""


def test_state_cycle_flagged_as_infinite_loop():
    # index 0 and index 2 are byte-identical -> first repeat at index 2
    pts = [pt(5, {"x": 1}), pt(6, {"x": 2}), pt(5, {"x": 1})]
    out = apply_step_limits(pts, True)  # budget exhausted + cycle
    assert len(out) == 3
    assert out[-1]["event"] == "infinite_loop_detected"
    assert "infinite loop" in out[-1]["exception_msg"]
    assert "5" in out[-1]["exception_msg"]


def test_stdout_excluded_from_fingerprint():
    # stdout differs but is excluded from the fingerprint, so the final state
    # still matches an earlier one; pt6 is a real loop body between the two
    # sightings -> genuine cycle.
    pts = [pt(5, {"x": 1}, stdout="a"), pt(6, {"x": 2}), pt(5, {"x": 1}, stdout="abc")]
    out = apply_step_limits(pts, True)
    assert out[-1]["event"] == "infinite_loop_detected"


def test_adjacent_duplicate_final_state_is_not_a_loop():
    # The surround-regions DFS bug: a multi-part `if` line traces as several
    # basic blocks with no observable change; cut off at the step cap on the
    # SECOND such block, the final state equals its immediate predecessor
    # (empty loop body). That is not a cycle -- it is too long.
    pts = [pt(1, {"i": 0}), pt(2, {"i": 1}), pt(6, {"i": 2}), pt(6, {"i": 2})]
    out = apply_step_limits(pts, True)
    assert out[-1]["event"] == "instruction_limit_reached"
    assert "smaller input" in out[-1]["exception_msg"]


def test_short_run_duplicate_final_state_is_not_a_loop():
    # A 3-long identical tail run, program otherwise progressing, no earlier
    # sighting of the repeated state -> below the spin threshold -> too long.
    pts = [pt(1, {"i": 0}), pt(2, {"i": 1}),
           pt(9, {"s": 0}), pt(9, {"s": 0}), pt(9, {"s": 0})]
    out = apply_step_limits(pts, True)
    assert out[-1]["event"] == "instruction_limit_reached"


def test_single_line_spin_flagged_via_spin_flag():
    # while(true); -- ONLY_ONE_REC_PER_LINE dedup collapses the spin to ~2
    # points before the classifier runs, so vg_to_opt_trace sets spin_at_cap
    # from the RAW pre-dedup tail. With the flag, even a 2-point trace is a loop.
    pts = [pt(1, {}), pt(1, {})]
    out = apply_step_limits(pts, True, spin_at_cap=True)
    assert out[-1]["event"] == "infinite_loop_detected"
    assert "infinite loop" in out[-1]["exception_msg"]


def test_adjacent_pair_without_spin_flag_is_too_long():
    # Same 2-point adjacent-identical shape WITHOUT the spin flag (the DFS
    # cut-off shape) stays "too long", not a loop.
    pts = [pt(1, {}), pt(1, {})]
    out = apply_step_limits(pts, True, spin_at_cap=False)
    assert out[-1]["event"] == "instruction_limit_reached"


def test_state_repeat_not_flagged_when_terminated_within_budget():
    # identical observable state at index 0 and 2, but program returned on
    # its own (budget NOT exhausted) -> must NOT be called an infinite loop
    pts = [pt(5, {"x": 1}), pt(6, {"x": 2}), pt(5, {"x": 1})]
    pts[-1]["event"] = "return"
    out = apply_step_limits(pts, False)
    assert len(out) == 3
    assert out[-1]["event"] == "return"
    assert out[-1].get("exception_msg", "") == ""


def test_same_cycle_flagged_only_when_budget_exhausted():
    def cyc():
        return [pt(5, {"x": 1}), pt(6, {"x": 2}), pt(5, {"x": 1})]
    assert apply_step_limits(cyc(), False)[-1]["event"] != "infinite_loop_detected"
    assert apply_step_limits(cyc(), True)[-1]["event"] == "infinite_loop_detected"


def test_long_not_stuck_gets_budget_message():
    pts = [pt(1, {"i": 0}), pt(1, {"i": 1}), pt(1, {"i": 2})]  # distinct states
    out = apply_step_limits(pts, True)
    assert out[-1]["event"] == "instruction_limit_reached"
    assert "smaller input" in out[-1]["exception_msg"]


def test_display_ceiling_truncates():
    pts = [pt(1, {"i": n}) for n in range(10)]  # 10 distinct states
    out = apply_step_limits(pts, False, display_cap=5)
    assert len(out) == 5
    assert out[-1]["event"] == "instruction_limit_reached"
    assert "smaller input" in out[-1]["exception_msg"]


def test_no_false_positive_on_distinct_states():
    pts = [pt(1, {"i": n}) for n in range(5)]
    pts[-1]["event"] = "return"
    out = apply_step_limits(pts, False)
    assert len(out) == 5
    assert out[-1]["event"] == "return"


def test_cycle_beyond_display_cap_is_instruction_limit():
    # first state repeat is BEYOND display_cap -> not shown as a loop; the
    # displayed window has no cycle, so it is labeled too-long at the ceiling
    pts = [pt(n, {"i": n}) for n in range(6)]      # 6 distinct states
    pts.append(pt(0, {"i": 0}))                    # repeat of index 0, at index 6
    out = apply_step_limits(pts, True, display_cap=5)
    assert len(out) == 5
    assert out[-1]["event"] == "instruction_limit_reached"
    assert "smaller input" in out[-1]["exception_msg"]


def test_early_call_then_step_line_repeat_is_not_a_loop():
    # A `call` event and the same-line body `step_line` share an identical
    # fingerprint (event is excluded from the fingerprint), so they look like a
    # repeat -- but entering a function and running its first line is NOT a
    # cycle. The program is merely too long: its FINAL captured state is novel.
    # Regression: this used to trim at the coincidental repeat (index 1) and
    # mislabel a correct, terminating program as an infinite loop.
    pts = [
        pt(12, {"x": 1}, event="call"),       # enter TreeNode::TreeNode
        pt(12, {"x": 1}, event="step_line"),  # its body, identical fingerprint
        pt(13, {"x": 2}),
        pt(14, {"x": 3}),
        pt(20, {"x": 4}),                     # novel final state -> still running
    ]
    out = apply_step_limits(pts, True)
    assert out[-1]["event"] == "instruction_limit_reached"
    assert "smaller input" in out[-1]["exception_msg"]
    assert len(out) == 5


def test_mid_trace_state_repeat_is_not_a_loop_when_final_state_novel():
    # A loop header revisited after per-iteration work whose heap allocations
    # are unreachable (leaked) at the sampling instant produces two identical
    # observable states mid-trace. That is not a cycle; the program moves on and
    # is cut off at a fresh state. Must be too-long, not an infinite loop.
    pts = [
        pt(88, {"t": 0}),   # loop header, iteration 1
        pt(15, {"t": 0}),
        pt(88, {"t": 0}),   # loop header again -- identical to index 0
        pt(16, {"t": 1}),
        pt(17, {"t": 2}),   # novel final state
    ]
    out = apply_step_limits(pts, True)
    assert out[-1]["event"] == "instruction_limit_reached"
    assert len(out) == 5


def test_infinite_loop_flagged_when_final_state_recurs():
    # A genuine loop is cut off INSIDE its cycle, so the final captured state
    # has been seen before. Preamble then two iterations of an (A, B) cycle.
    pts = [
        pt(1, {"i": 0}),                    # preamble
        pt(5, {"x": 0}), pt(6, {"x": 0}),   # iteration 1
        pt(5, {"x": 0}), pt(6, {"x": 0}),   # iteration 2 -> final state recurs
    ]
    out = apply_step_limits(pts, True)
    assert out[-1]["event"] == "infinite_loop_detected"
    assert "6" in out[-1]["exception_msg"]


def test_fingerprint_differs_on_line_and_matches_on_state():
    assert fingerprint(pt(1, {"i": 0})) == fingerprint(pt(1, {"i": 0}, stdout="z"))
    assert fingerprint(pt(1, {"i": 0})) != fingerprint(pt(2, {"i": 0}))
    assert fingerprint(pt(1, {"i": 0})) != fingerprint(pt(1, {"i": 1}))


# --- drop_entry_duplicates: GCC 13's extra step before each call ------------
# GCC 13 emits a second line-table entry for a function's opening line, which
# valgrind reports as a step_line on the CALLEE's first line while the stack
# still shows only the caller, immediately followed by the real `call` event.

def fpt(line, frame, event="step_line", locals_=None):
    p = pt(line, locals_, event=event)
    p["stack_to_render"][0]["frame_id"] = frame
    return p


def lines_events(points):
    return [(p["line"], p["event"]) for p in points]


def test_entry_duplicate_dropped():
    pts = [fpt(6, "main"), fpt(1, "main"), fpt(1, "fib1", "call"),
           fpt(2, "fib1")]
    assert lines_events(drop_entry_duplicates(pts)) == [
        (6, "step_line"), (1, "call"), (2, "step_line")]


def test_loop_on_same_line_kept():
    pts = [fpt(5, "main", locals_={"i": 0}), fpt(5, "main", locals_={"i": 1})]
    assert len(drop_entry_duplicates(pts)) == 2


def test_recursive_call_same_line_kept():
    # a one-line function calling itself: the caller really is on line 3
    pts = [fpt(3, "f1"), fpt(3, "f2", "call")]
    assert lines_events(drop_entry_duplicates(pts)) == [
        (3, "step_line"), (3, "call")]


def test_caller_already_on_callee_line_kept():
    # the caller sat on line 1 before the call (one-liner main): not spurious
    pts = [fpt(1, "main"), fpt(1, "main"), fpt(1, "g1", "call")]
    assert len(drop_entry_duplicates(pts)) == 3


# --- fix_call_frames: GCC 13's call point mirrors the caller ----------------
# At a `call` event the pushed frame is reported as a copy of the CALLER (its
# func_name, its stack address, its locals) until the next point.

def frame(func, fid, locals_):
    return {"func_name": func, "frame_id": fid, "unique_hash": func + "_" + fid,
            "ordered_varnames": list(locals_), "encoded_locals": dict(locals_)}


def stackpt(line, event, frames):
    return {"line": line, "event": event, "stdout": "", "globals": {}, "heap": {},
            "stack_to_render": frames}


def test_call_frame_takes_the_callee_from_the_next_point():
    main = frame("main", "AD0_0", {})
    caller = frame("isEven(int)", "AB0_1", {"n": 3})
    mirror = frame("isEven(int)", "AB0_2", {"n": "<UNINITIALIZED>"})
    callee = frame("isOdd(int)", "A90_2", {"n": 2})
    pts = [stackpt(4, "step_line", [main, caller]),
           stackpt(6, "call", [main, caller, mirror]),
           stackpt(7, "step_line", [main, caller, callee])]
    out = fix_call_frames(pts)
    top = out[1]["stack_to_render"][-1]
    assert top["func_name"] == "isOdd(int)"
    assert top["unique_hash"] == "isOdd(int)_A90_2"
    assert top["ordered_varnames"] == ["n"]
    assert out[1]["stack_to_render"][:2] == [main, caller]
    # the next point's frame is copied, not shared
    assert top is not out[2]["stack_to_render"][-1]


def test_callers_loop_local_does_not_reach_the_call_frame():
    caller = frame("place(int)", "AA0_1", {"c": 0, "r": 0})
    mirror = frame("place(int)", "AA0_2", {"c": "<UNINITIALIZED>", "r": "<UNINITIALIZED>"})
    callee = frame("place(int)", "A70_2", {"r": 1})
    out = fix_call_frames([stackpt(10, "call", [caller, mirror]),
                           stackpt(11, "step_line", [caller, callee])])
    assert out[0]["stack_to_render"][-1]["ordered_varnames"] == ["r"]


def test_return_value_is_not_copied_back_into_the_call_frame():
    caller = frame("main", "AD0_0", {})
    mirror = frame("main", "AD0_1", {})
    callee = frame("f(int)", "A90_1", {"n": 1, "__return__": 2})
    out = fix_call_frames([stackpt(2, "call", [caller, mirror]),
                           stackpt(2, "return", [caller, callee])])
    top = out[0]["stack_to_render"][-1]
    assert "__return__" not in top["encoded_locals"]
    assert "__return__" not in top["ordered_varnames"]


def test_call_left_alone_when_the_next_point_is_at_another_depth():
    caller = frame("main", "AD0_0", {})
    mirror = frame("main", "AD0_1", {})
    pts = [stackpt(2, "call", [caller, mirror]), stackpt(3, "step_line", [caller])]
    assert fix_call_frames(pts)[0]["stack_to_render"][-1] is mirror


# --- fix_precall_lines: amd64 reports the call site at the callee's line ----
# On amd64 the step that makes a call carries the CALLEE's opening line as its
# point line, while the caller's own frame (correctly) records the call site.

def linept(line, event, frame_lines):
    p = stackpt(line, event, [frame("f%d" % i, "F%d_%d" % (i, i), {}) for i in range(len(frame_lines))])
    for f, l in zip(p["stack_to_render"], frame_lines):
        f["line"] = l
    return p


def test_precall_step_takes_the_callers_line():
    pts = [linept(5, "step_line", [5]), linept(1, "step_line", [6]),
           linept(1, "call", [6, 1]), linept(2, "step_line", [6, 2])]
    assert [p["line"] for p in fix_precall_lines(pts)] == [5, 6, 1, 2]


def test_step_line_without_a_following_call_is_left_alone():
    # a point line that disagrees with its frame elsewhere (return glitches)
    pts = [linept(4, "step_line", [6, 2]), linept(5, "step_line", [6, 5])]
    assert [p["line"] for p in fix_precall_lines(pts)] == [4, 5]


def test_arm64_shape_is_unchanged():
    pts = [linept(6, "step_line", [6]), linept(1, "call", [6, 2])]
    assert [p["line"] for p in fix_precall_lines(pts)] == [6, 1]


if __name__ == "__main__":
    tests = sorted(
        (k, v) for k, v in globals().items()
        if k.startswith("test_") and callable(v)
    )
    for name, fn in tests:
        fn()
        print("ok " + name)
    print("ALL PASS (%d tests)" % len(tests))
