"""The same writer transport policy applies before and after a fork."""


def configure_writer(llm, flags, *, no_provider_reasoning, limit):
    llm.evalium_native_single_call = "native_single_call" in flags
    llm.evalium_single_submission = "single_submission" in flags
    llm.evalium_recover_submissions = "recover_submissions" in flags
    llm._no_provider_reasoning = no_provider_reasoning
    llm._call_limit = limit
