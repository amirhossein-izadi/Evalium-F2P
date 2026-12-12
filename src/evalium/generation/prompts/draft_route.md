Your test passed on both revisions. On repeated runs its body executed no changed
statement on the fixed revision. Check the receiver class, entry point, and input
against the issue. An entry line is evidence of a call, not of the affected branch.
When the receiver differs from the changed class, check the base package bindings
for public names of that class. They are static hints, not proof of behavior.
Keep the issue scenario and use a supported receiver for construction and calls.
Do not repeat the previous test. Submit exactly one tool call.
Use the public API and keep the expected outcome grounded in the issue. Never
assert coverage, implementation details, or an observed result just to force a
failure. Submit one complete corrected unittest with submit_test now.
