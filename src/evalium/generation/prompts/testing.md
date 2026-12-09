Design one regression test around a publicly observable behavior.

* Oracle. Identify what the caller can observe and what in the issue, public documentation or prior examples supports the expected result. A prior example can establish setup while leaving the new expectation to the issue.
* Input partition. Choose a representative affected input. If the requirement distinguishes it from a neighboring valid case, consider holding the setup fixed and varying that one input. Add an assertion for the neighbor only when its expected behavior has independent support.
* Reach and observe. Call the public entry point that reaches the changed decision. Observe its result, state change or documented exception. Check that the old behavior would violate the assertion for the intended reason.
* Diagnose. A failure during import or fixture setup gives no evidence about the changed behavior. If the test already reproduces the issue reliably, preserve its behavioral check during refinement.
