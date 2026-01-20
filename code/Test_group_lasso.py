import contextlib
import copy
import importlib
import importlib.util
import io
import json
import time
from pathlib import Path
import numpy as np
import utils


CONFIG_PATH = Path(__file__).resolve().parent / "config" / "solvers.json"
GROUND_TRUTH_SOLVER = "gl_cvx_mosek"

FIELD_WIDTHS = {
    "time": 6,
    "iters": 5,
    "fval": 8,
    "f_gap": 10,
    "x_gap": 10,
    "x_norm": 8,
    "sparsity": 8,
    "f_err": 10,
    "x_err": 10
}

SOLVER_DEPENDENCIES = {
    "gl_cvx_mosek": [("cvxpy", "cvxpy"), ("mosek", "MOSEK Python API")],
    "gl_cvx_gurobi": [("cvxpy", "cvxpy"), ("gurobipy", "gurobipy")],
    "gl_mosek": [("mosek", "MOSEK Python API")],
    "gl_gurobi": [("gurobipy", "gurobipy")],
}

LOG_KEYS = ("log_path", "result_path", "sol_path", "solution_path", "ground_truth_path")


def load_config(config_path: Path = CONFIG_PATH):
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as f:
        return json.load(f)

def summarize_metrics(x_sol, iters, out_dict, runtime, f_real, u_real, A, b, mu): 
    """根据求解结果计算统一评测指标"""
    result = {
        "status": "OK",
        "time": runtime,
        "iters": iters if iters is not None else out_dict.get("iter"),
        "f_err": None,
        "x_err": None,
    }

    f_val = out_dict.get("fval")
    if f_val is None and x_sol is not None:
        f_val = utils.calc_objective(x_sol, A, b, mu)
    result["fval"] = f_val
    result["f_gap"] = None if f_val is None else f_val - f_real
    result["f_error"] = None

    if x_sol is not None:
        u_norm = np.linalg.norm(u_real, "fro")
        x_norm = np.linalg.norm(x_sol, "fro")
        result["x_gap"] = np.linalg.norm(x_sol - u_real, "fro")
        result["x_norm"] = x_norm
        result["sparsity"] = utils.sparsity(x_sol)
        
    else:
        result["x_gap"] = None
        result["sparsity"] = None

    return result


def run_solver(solver_cfg: dict, x0, A, b, mu, f_real, u_real, force_run=False):
    if not solver_cfg.get("enabled", True) and not force_run:
        return {"status": "SKIPPED", "reason": "disabled by config"}, None

    available, reason = check_solver_availability(solver_cfg["name"].lower())
    if not available:
        return {"status": "SKIPPED", "reason": reason}, None

    module_name = solver_cfg.get("module") or solver_cfg["name"]
    func_name = solver_cfg.get("function") or solver_cfg["name"]

    try:
        module = importlib.import_module(module_name)
        solver_func = getattr(module, func_name)
    except ModuleNotFoundError:
        return {"status": "NOT FOUND", "reason": f"module {module_name} missing"}, None
    except AttributeError:
        return {"status": "ERROR", "reason": f"function {func_name} missing"}, None
    except ImportError as exc:
        return {"status": "SKIPPED", "reason": str(exc)}, None

    opts = copy.deepcopy(solver_cfg.get("opts") or {})
    opts.setdefault("method", solver_cfg["name"])

    buffer = io.StringIO()
    try:
        t0 = time.time()
        with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
            x_sol, iters, out = solver_func(x0.copy(), A, b, mu, opts)
        runtime = time.time() - t0
    except Exception as exc:
        return {"status": "CRASHED", "reason": str(exc)}, None

    out = out or {}
    captured_text = buffer.getvalue().strip()
    if captured_text:
        out.setdefault("stdout", captured_text)
    summary = summarize_metrics(x_sol, iters, out, runtime, f_real, u_real, A, b, mu)
    summary["raw"] = out
    return summary, x_sol


def format_row(name: str, metrics: dict, metric_fields: list) -> str:
    if metrics.get("status") not in {"OK", "done"}:
        reason = metrics.get("reason", "")
        return f"{name:<18} | {metrics.get('status','?'):<10} {reason}"

    field_values = []
    for field in metric_fields:
        val = metrics.get(field)
        width = FIELD_WIDTHS.get(field, 10)
        if isinstance(val, (float, int)) and val is not None:
            if field == "time":
                field_values.append(f"{val:>{width}.4f}")
            elif field in {"iters"}:
                field_values.append(f"{int(val):>{width}d}")
            elif field == "fval":
                field_values.append(f"{val:>{width}.6f}")
            elif field == "x_norm":
                field_values.append(f"{val:>{width}.4f}")
            elif field == "sparsity":
                field_values.append(f"{val:>{width}.4f}")
            elif field == "f_gap":
                base_width = max(width - 4, 4)
                scaled = val / 1e-5
                field_values.append(f"{scaled:>{base_width}.3f}e-05")
            else:
                field_values.append(f"{val:>{width}.3e}")
        else:
            field_values.append(f"{str(val):>{width}}")
    return f"{name:<18} | " + " | ".join(field_values)


def check_solver_availability(solver_name: str):
    deps = SOLVER_DEPENDENCIES.get(solver_name, [])
    missing = []
    for module_name, desc in deps:
        if importlib.util.find_spec(module_name) is None:
            missing.append(desc)
    if missing:
        return False, f"缺少依赖: {', '.join(missing)}"
    return True, None


def collect_log_notes(solver_name: str, raw_out: dict):
    notes = []
    if not raw_out:
        return notes
    for key in LOG_KEYS:
        path = raw_out.get(key)
        if path:
            notes.append((solver_name, key, path))
    return notes


def save_ground_truth(x_sol, f_val):
    gt_path = utils.get_artifact_file('log', 'gl_cvx_mosek', 'gl_cvx_mosek_ground_truth.npz')
    np.savez(gt_path, x=x_sol, fval=f_val)
    return str(gt_path)


def apply_ground_truth_errors(metrics, x_sol, ground_truth):
    if metrics.get("status") not in {"OK", "done"} or not ground_truth:
        metrics["f_err"] = None
        metrics["x_err"] = None
        return

    f_val = metrics.get("fval")
    gt_fval = ground_truth.get("fval")
    metrics["f_err"] = None if f_val is None or gt_fval is None else f_val - gt_fval
    metrics["x_err"] = None
    gt_x = ground_truth.get("x")
    if x_sol is not None and gt_x is not None:
        metrics["x_err"] = float(np.linalg.norm(x_sol - gt_x))


def find_ground_truth_solver(config):
    for solver_cfg in config.get("solvers", []):
        if solver_cfg["name"] == GROUND_TRUTH_SOLVER:
            return solver_cfg
    return None


def main():
    config = load_config()
    seed = config.get("data", {}).get("seed")
    x0, A, b, mu, u = utils.generate_data(seed) if seed is not None else utils.generate_data()

    f_real = utils.calc_objective(u, A, b, mu)
    print("\n" + "=" * 80)
    print("Generating Data...")
    print(f"  Seed: {seed}")
    print(f"  Shape A: {A.shape}, mu: {mu}")
    print(f"  f(u*)    : {f_real:.6}")
    print(f"  ||u*||_F : {np.linalg.norm(u, 'fro'):.4f}")
    print(f"  Sparsity : {utils.sparsity(u):.4f}")
    print("=" * 80 + "\n")

    metric_fields = config.get("metrics", ["time", "iters", "fval", "f_gap", "sparsity"])
    metric_fields = ["time" if f == "cpu_time" else f for f in metric_fields]
    # always include these fields for table output
    for extra in ("f_err", "x_err", "x_gap", "x_norm"):
        if extra not in metric_fields:
            metric_fields.append(extra)
    desired_order = ["fval", "f_gap", "f_err", "x_gap", "x_err", "x_norm", "sparsity"]
    non_desired = [f for f in metric_fields if f not in desired_order]
    ordered_desired = [f for f in desired_order if f in metric_fields]
    metric_fields = non_desired + ordered_desired
    header = f"{'Solver':<18} | " + " | ".join(
        f"{field:^{FIELD_WIDTHS.get(field, 10)}}" for field in metric_fields
    )
    print(header)
    print("-" * len(header))

    log_notes = []
    results = []
    fvals_map = {}

    gt_solver_cfg = find_ground_truth_solver(config)
    ground_truth = None
    if gt_solver_cfg is not None:
        gt_metrics, gt_x = run_solver(gt_solver_cfg, x0, A, b, mu, f_real, u, force_run=True)
        if gt_metrics.get("status") == "OK" and gt_x is not None:
            ground_truth = {"x": gt_x, "fval": gt_metrics.get("fval")}
            gt_path = save_ground_truth(gt_x, gt_metrics.get("fval"))
            gt_metrics.setdefault("raw", {})
            gt_metrics["raw"]["ground_truth_path"] = gt_path
        # collect fvals if solver returned them
        raw_gt = gt_metrics.get('raw', {}) or {}
        if raw_gt.get('fvals'):
            fvals_map[gt_solver_cfg['name']] = raw_gt.get('fvals')
        apply_ground_truth_errors(gt_metrics, gt_x, ground_truth)
        results.append((gt_solver_cfg["name"], gt_metrics))
        log_notes.extend(collect_log_notes(gt_solver_cfg["name"], gt_metrics.get("raw")))

    for solver_cfg in config.get("solvers", []):
        if solver_cfg["name"] == GROUND_TRUTH_SOLVER:
            continue
        metrics, x_sol = run_solver(solver_cfg, x0, A, b, mu, f_real, u)
        apply_ground_truth_errors(metrics, x_sol, ground_truth)
        raw = metrics.get('raw', {}) or {}
        if raw.get('fvals'):
            fvals_map[solver_cfg['name']] = raw.get('fvals')
        results.append((solver_cfg["name"], metrics))
        log_notes.extend(collect_log_notes(solver_cfg["name"], metrics.get("raw")))

    for solver_name, metrics in results:
        print(format_row(solver_name, metrics, metric_fields))

    print("-" * len(header))
    print("Note: time are evaluated by outer script.")
    print("Done.")

    # Plot convergence curves for solvers that returned fvals
    if fvals_map:

        img_dir = utils.get_artifact_dir('image')
        out_path = img_dir / 'convergence_all.png'
        saved = utils.plot_convergence(fvals_map, out_file=out_path, title='Convergence curves')

        time_map = {}
        for name, metrics in results:
            if name in fvals_map:
                t = metrics.get('time')
                if t is None:
                    raw = metrics.get('raw', {}) or {}
                    t = raw.get('time')
                time_map[name] = t
        out_path_time = img_dir / 'convergence_all_time.png'
        saved2 = utils.plot_convergence(fvals_map, out_file=out_path_time, title='Convergence vs time', time_map=time_map)





if __name__ == "__main__":
    main()