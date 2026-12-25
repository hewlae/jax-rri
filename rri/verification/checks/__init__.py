"""Run numerical checks and save the report before enforcing all gates."""

from ...casefiles import ATTRIBUTION, fingerprint, write_json
from ...domain import load_case
from ...paths import verification_dir
from ...runtime import package_files, runtime_metadata
from ...solver import Settings
from ..cases.official import prepare
from .conservation import verify_rain_conversion, verify_reach_accounting
from .convergence import verify_coupling_refinement, verify_refinement, verify_river_accuracy_failure
from .gradients import verify_finite_difference, verify_levee_boundary, verify_zero_exchange_head
from .restart import verify_restart


def verify(data):
    run = verification_dir(data, "run-")
    prepared = prepare(data, "rectangle-infiltration") / "input"
    case = load_case(prepared)
    rain_conversion = verify_rain_conversion(prepared, case)
    settings = Settings(case.dt, case.river_dt, limit=256, adjoint=True)
    finite_difference = verify_finite_difference(case, settings)
    levee_boundary = verify_levee_boundary()
    zero_exchange_head = verify_zero_exchange_head()

    converging = load_case(prepare(data, "rectangle-wet") / "input")
    refinement, refinement_pass = verify_refinement(converging, settings)

    split_case = load_case(prepare(data, "rectangle-cal-train") / "input")
    river_accounting = verify_reach_accounting(split_case)
    restart = verify_restart(split_case, run)
    river_accuracy = verify_river_accuracy_failure(split_case)
    split_refinement, split_pass = verify_coupling_refinement(split_case)

    report = {
        "attribution": ATTRIBUTION, "derived_program": "Calculation results from a modified RRI implementation",
        "runtime": runtime_metadata(), "project_source_sha256": fingerprint(package_files()),
        "rain_conversion": rain_conversion,
        "finite_difference": finite_difference,
        "levee_boundary": levee_boundary,
        "zero_exchange_head": zero_exchange_head,
        "refinement": refinement, "refinement_passed": refinement_pass,
        "coupling_refinement": split_refinement, "coupling_refinement_passed": split_pass,
        "river_discharge_accounting": river_accounting,
        "restart": restart,
        "river_accuracy_failure": river_accuracy,
    }
    write_json(run / "verification.json", report)
    if not (rain_conversion["passed"] and finite_difference["passed"] and levee_boundary["passed"]
            and zero_exchange_head["passed"] and refinement_pass and split_pass
            and river_accounting["passed"] and restart["passed"] and river_accuracy["passed"]):
        raise ArithmeticError(f"Numerical verification failed; see {run}")
    return run
