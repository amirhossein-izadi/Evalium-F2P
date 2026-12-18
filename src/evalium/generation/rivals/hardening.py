"""Improve a test against public training rivals with measured no-loss promotion."""

import json

from ...artifacts import sha, write_json
from ...scoring.outcomes import outcome
from .assertion_repair import MAX_REPAIRS, propose
from .edit_identity import tree_id
from ..prompts.rendering import hardening_guidance, hardening_v2_guidance, isolated_guidance
from .saturated import saturated_decision
from .review_probes import observe_twice, public_rivals, variant_worker
from ..pipeline.runtime import run_turn


def review_policy(first, controls):
    """A surviving public edit warrants review, but is not a held-out kill."""
    if not first["reference_eligible"]:
        return "repair_reference"
    outcomes = first["outcomes"]
    if "accepted" in outcomes.values():
        return "review_gap"
    if not controls:
        return "no_rivals"
    if (set(outcomes) == set(controls) and all(x == "rejected" for x in outcomes.values())
            and all(c["status"] == "passed" for c in controls.values())):
        return "all_detected"
    return "no_confirmed_gap"


def route_review(decision, arm, flags):
    """Choose a writer path after measuring the shared draft, before any review."""
    if decision == "review_gap" and arm == "hardening_control":
        return "unreviewed_gap"
    if decision in {"no_rivals", "no_confirmed_gap", "all_detected"} and "guided_fallback" in flags:
        return "guided_fallback"
    return decision


def guided_promotion(incumbent, trial, screens):
    """Allow a Guided tie-break only after retaining all known detections and P2P."""
    from ..candidates.selection import select_candidate

    result = promotion(incumbent, trial)
    if result["reason"] != "no_demonstrated_gain":
        return result
    by_file = {s["artifact"]: s for s in screens}
    before, after = (by_file[r["artifact"]] for r in (incumbent, trial))
    selected, reason = select_candidate([before, after], prefer_revision_on_tie=True)
    if selected is after and after["sha256"] != before["sha256"]:
        return {**result, "reason": "guided_" + reason, "promoted": True}
    return result


def promotion(incumbent, trial):
    """An inconclusive replay cannot establish retention or a new detection."""
    before = incumbent['outcomes']
    after = trial['outcomes']
    lost = sorted(key for key, result in before.items() if result == 'rejected' and after.get(key) != 'rejected')
    gained = sorted(key for key, result in before.items() if result == 'accepted' and after.get(key) == 'rejected')
    if not trial['reference_eligible']:
        reason = 'reference_ineligible'
    elif not incumbent['reference_eligible']:
        reason = 'reference_recovered'
    elif lost:
        reason = 'lost_detection'
    elif not gained:
        reason = 'no_demonstrated_gain'
    else:
        reason = 'new_detection_without_loss'
    return {'reason': reason, 'gained': gained, 'lost': lost,
            'promoted': reason in {'reference_recovered', 'new_detection_without_loss'}}


def verify_measurement(row, candidate, controls):
    head = row["head_joint"]
    if candidate["behavioral_candidate"] is not (head is not None) or (head and head["revision"] != "head"):
        raise ValueError("Missing or unexpected joint P2P")
    eligible = bool(head and head["status"] == "passed" and head.get("panel", {}).get("status") == "passed")
    if (row["reference_eligible"] is not eligible
            or row["artifact"] != candidate["artifact"] or row["sha256"] != candidate["sha256"]):
        raise ValueError("Training measurement disagrees with screening or joint P2P")
    expected = {key for key, check in controls.items() if check["status"] == "passed"} if eligible else set()
    observations = row["observations"]
    if set(observations) != expected or any(
        len(runs) != 2 or any(ob["revision"] != "head" for ob in runs) for runs in observations.values()
    ):
        raise ValueError("Incomplete training replay")
    test = candidate["observations"][0].get("test")
    if row["outcomes"] != {k: outcome(v, test) for k, v in observations.items()}:
        raise ValueError("Training outcome disagrees with observations")


class Hardening:
    def __init__(self, sandbox, directory, *, rivals=None, isolated=False, review_sha=None):
        self.review_sha = review_sha
        self.isolated = isolated
        self.gap_assertions = False
        self.repairs = 0
        self.sandbox = sandbox
        self.directory = directory
        self.rivals = public_rivals(sandbox) if rivals is None else rivals
        self.controls = {}
        self.qualification = None
        self.rows = []

    def measure(self, attempt):
        source = (self.directory / attempt['artifact']).read_bytes()
        if sha(source) != attempt['sha256']:
            raise ValueError('Screened hardening candidate digest mismatch')
        joint = None
        if attempt['behavioral_candidate']:
            joint = self.sandbox.observe('head', source, 'combined')
        eligible = bool(joint and joint['status'] == 'passed' and joint.get('panel', {}).get('status') == 'passed')
        row = {'artifact': attempt['artifact'], 'sha256': attempt['sha256'], 'reference_eligible': eligible,
               'head_joint': joint, 'outcomes': {}, 'observations': {}}
        if not eligible:
            return row
        test = attempt['observations'][0].get('test')
        for key, rival in self.rivals.items():
            if self.controls.get(key, {}).get('status', 'passed') != 'passed':
                continue
            with variant_worker(self.sandbox, rival) as worker:
                if key not in self.controls:
                    self.controls[key] = worker.observe('head', b'', 'panel')
                if self.controls[key]['status'] != 'passed':
                    continue
                result = observe_twice(worker, source, test)
            row['outcomes'][key] = result['outcome']
            row['observations'][key] = result['runs']
        return row

    def consider(self, reviewer, incumbent):
        """Re-screen each derived candidate, charging sandbox work but no writer turn."""
        while True:
            attempt = reviewer.attempts[-1]
            trial = self.measure(attempt)
            trial['promotion'] = promotion(incumbent, trial)
            if self.review_sha:
                trial["promotion"] = saturated_decision(
                    trial["promotion"], self.directory, incumbent, trial, reviewer.attempts, self.controls, self.review_sha
                )
            if self.gap_assertions:
                from .gap_assertions import verify_gain

                trial["promotion"] = verify_gain(
                    trial["promotion"], self.directory, incumbent, trial, allow_fixtures=self.qualification is not None
                )
            self.rows.append(trial)
            if trial['promotion']['promoted']:
                return trial
            if (not self.isolated or self.repairs >= MAX_REPAIRS or trial["reference_eligible"]
                    or not incumbent["reference_eligible"] or "accepted" not in incumbent["outcomes"].values()):
                return incumbent
            repair = propose((self.directory / incumbent["artifact"]).read_bytes(),
                             (self.directory / attempt["artifact"]).read_bytes(), attempt["observations"])
            if not repair or any(a["sha256"] == sha(repair.source) for a in reviewer.attempts):
                return incumbent
            self.repairs += 1
            artifact = f"repair-{self.repairs}.py"
            (self.directory / artifact).write_bytes(repair.source)
            reviewer.attempts.append({
                "artifact": artifact, "sha256": sha(repair.source), "behavior": attempt["behavior"],
                "assertion_repair": repair.evidence, **self.sandbox.verify(repair.source, repeats=2),
            })
            reviewer.limit += 1  # Synthetic rows are not model submissions.
            reviewer.save_screening()

    def run_guided(self, branch, reviewer, prompt):
        """Use the ordinary Guided turn. Recheck each revision on the original rivals."""
        incumbent = self.rows[0]
        branch.send_message(prompt)
        run_turn(branch)
        for attempt in reviewer.attempts[1:]:
            trial = self.measure(attempt)
            trial["promotion"] = guided_promotion(incumbent, trial, reviewer.attempts)
            self.rows.append(trial)
            if trial["promotion"]["promoted"]:
                incumbent = trial
        self.save(incumbent)

    def run(self, branch, reviewer, first_prompt, *, repair_reference=False):
        if not self.rows:
            self.rows.append(self.measure(reviewer.attempts[0]))
        incumbent = self.rows[0]
        writer = branch.agent.llm
        reviewer.limit = writer._call_limit + 1
        guidance = isolated_guidance() if self.isolated else hardening_guidance()
        if self.review_sha:
            guidance = hardening_v2_guidance()
        prompt = first_prompt
        while len(writer._dispatches) < writer._call_limit:
            gaps = {key: value for key, value in incumbent['outcomes'].items() if value == 'accepted'}
            if incumbent['reference_eligible'] and not gaps and len(self.rows) > 1:
                break
            if repair_reference and not incumbent["reference_eligible"]:
                # The initial revision already carries the draft and its execution feedback.
                # No assertion-preservation instruction until the test actually runs.
                from ..prompts.rendering import reference_repair_guidance

                branch.send_message(first_prompt if len(self.rows) == 1 else reference_repair_guidance())
            else:
                source = (self.directory / incumbent['artifact']).read_text()
                feedback = [{'rival': self.rivals[key].describe(), 'incumbent': result}
                            for key, result in incumbent['outcomes'].items()]
                if self.gap_assertions and gaps:
                    from .gap_assertions import GUIDANCE, edit_contrast

                    guidance = GUIDANCE
                    for item, key in zip(feedback, incumbent["outcomes"], strict=True):
                        if key in gaps:
                            if self.qualification:
                                item["validated_input_change"] = self.qualification["confirmed"][key]
                                item["evidence"] = ("A transformed draft passed on the fix with P2P and "
                                                    "failed twice on base and twice at an assertion on this edit. "
                                                    "Check the issue independently before using this input.")
                            edit = self.rivals[key]
                            item.update(edit_contrast((self.sandbox.case.head / edit.path).read_bytes(), edit))
                branch.send_message(guidance + '\n' + prompt + '\nIncumbent:\n' + source
                                    + '\nTraining observations:\n' + json.dumps(feedback))
            prompt = ''
            previous = len(reviewer.attempts)
            completed = run_turn(branch)
            if len(reviewer.attempts) == previous:
                break
            incumbent = self.consider(reviewer, incumbent)
            if self.isolated:
                prompt = json.dumps({"last_decision": self.rows[-1]["promotion"],
                                     "automatic_repairs_used": self.repairs})
            if not completed:
                break
        self.save(incumbent)

    def save(self, incumbent):
        write_json(self.directory / 'hardening.json', {
            **({"qualification": self.qualification} if self.qualification is not None else {}),
            **({"automatic_repairs": self.repairs} if self.isolated else {}),
            "protocol": "public-rivals-no-loss-v2" if self.review_sha else "public-rivals-no-loss-v1",
            "offered_edits": [
                {**r.describe(), "tree_id": tree_id(r.path, r.content)} for r in self.rivals.values()
            ],
            'controls': self.controls, 'attempts': self.rows, 'selected': incumbent['artifact'],
            'selected_sha256': incumbent['sha256'],
        })
