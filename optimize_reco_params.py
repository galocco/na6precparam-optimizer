#!/usr/bin/env python3
"""
Parameter optimization script for NA6P reconstruction using Optuna.
"""

import warnings

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn.utils.fixes")
warnings.filterwarnings(
    "ignore", category=DeprecationWarning, message=".*pkg_resources.*"
)
warnings.filterwarnings("ignore", message=".*is experimental.*")

import argparse
import csv
import importlib.util
from itertools import combinations
import json
import logging
import os
import re
import shlex
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict
import matplotlib.pyplot as plt

import optuna
from optuna.trial import Trial, TrialState


logger = logging.getLogger(__name__)
DEFAULT_RESULTS_DIR = (Path(__file__).resolve().parent / "results").resolve()


def save_pareto_summary(trials, objective_names, output_path: Path) -> None:
    """Save objective values and reconstruction parameters for the best trials."""
    rows = []
    parameter_names = set()
    for trial in trials:
        params = json.loads(trial.user_attrs.get("reconstructed_params", "{}")) or trial.params
        parameter_names.update(params)
        rows.append((trial, params))

    parameter_names = sorted(parameter_names)
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(
            ["trial_number"]
            + [f"objective:{name}" for name in objective_names]
            + [f"param:{name}" for name in parameter_names]
        )
        for trial, params in rows:
            writer.writerow(
                [trial.number] + list(trial.values)
                + [params.get(name, "") for name in parameter_names]
            )


def setup_logging(
    log_level: int = logging.INFO,
) -> None:
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    root_logger = logging.getLogger()
    root_logger.setLevel(log_level)
    root_logger.handlers.clear()

    console_handler = logging.StreamHandler()
    console_handler.setLevel(log_level)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)


def load_metric_function(module_path: str) -> tuple[Callable, tuple[str, ...], tuple[str, ...]]:
    """Load a metric and its ordered objective metadata from a Python module."""
    path = Path(module_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Metric module not found: {path}")

    spec = importlib.util.spec_from_file_location("metric_module", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module from {path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules["metric_module"] = module
    spec.loader.exec_module(module)

    if not hasattr(module, "metric_function"):
        raise AttributeError(
            f"Module {path} must define a 'metric_function(output_dir: str) -> float' function"
        )

    func = getattr(module, "metric_function")
    if not callable(func):
        raise TypeError(f"'metric_function' in {path} must be callable")

    directions = getattr(module, "OBJECTIVE_DIRECTIONS", None)
    names = getattr(module, "OBJECTIVE_NAMES", None)
    if (
        not isinstance(directions, (tuple, list)) or not directions
        or any(direction not in ("maximize", "minimize") for direction in directions)
        or not isinstance(names, (tuple, list)) or len(names) != len(directions)
        or any(not isinstance(name, str) or not name.strip() for name in names)
    ):
        raise ValueError(
            f"{path}: OBJECTIVE_DIRECTIONS must contain 'maximize' or 'minimize'; "
            "OBJECTIVE_NAMES must contain one nonempty name per direction"
        )
    return func, tuple(directions), tuple(names)


def load_param_ranges(config_path: str) -> Dict[str, Any]:
    """Load optimization parameter configuration from a JSON or JSON5 file."""
    path = Path(config_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Parameter ranges file not found: {path}")

    if path.suffix.lower() == ".json5":
        try:
            import json5
        except ImportError as exc:
            raise ImportError(
                "Loading .json5 files requires the optional 'json5' package. "
                "Install it with: pip install json5"
            ) from exc

        with open(path, "r", encoding="utf-8") as file_handle:
            data = json5.load(file_handle)
    else:
        with open(path, "r", encoding="utf-8") as file_handle:
            data = json.load(file_handle)

    if not isinstance(data, dict):
        raise ValueError(
            "Parameter ranges file must contain a JSON object at the top level"
        )

    parameters = data.get("parameters", data)
    if not isinstance(parameters, dict):
        raise ValueError("The 'parameters' section must be a JSON object")

    normalized: Dict[str, Any] = {
        "scalar": {},
        "iterated": {},
        "reco_options": {},
        "simulation_options": {},
    }
    for param_name, spec in parameters.items():
        normalized_spec = _normalize_param_spec(param_name, spec)
        if "iterations_param" in normalized_spec or "iterations" in normalized_spec:
            normalized["iterated"][str(param_name)] = normalized_spec
        else:
            normalized["scalar"][str(param_name)] = normalized_spec

    reco_options = data.get("reco_options", data.get("reconstruction_options", {}))
    if reco_options is None:
        reco_options = {}
    if not isinstance(reco_options, dict):
        raise ValueError(
            "The 'reco_options' (or 'reconstruction_options') section must be a JSON object"
        )
    normalized["reco_options"] = reco_options

    one_time_reco = data.get("one_time_reco", {})
    if not isinstance(one_time_reco, dict):
        raise ValueError("The 'one_time_reco' section must be a JSON object")
    normalized["one_time_reco"] = one_time_reco

    simulation_options = data.get("simulation_options", data.get("sim_options", {}))
    if simulation_options is None:
        simulation_options = {}
    if not isinstance(simulation_options, dict):
        raise ValueError(
            "The 'simulation_options' (or 'sim_options') section must be a JSON object"
        )
    normalized["simulation_options"] = simulation_options

    return normalized


def save_run_command(output_dir: Path, args: argparse.Namespace) -> Path:
    """Save the exact invocation and parsed CLI settings for this optimization."""
    command_path = output_dir / "run_command.txt"
    command = shlex.join([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]])
    settings = json.dumps(vars(args), indent=2, sort_keys=True)
    command_path.write_text(
        "Command:\n"
        f"{command}\n\n"
        "Parsed settings:\n"
        f"{settings}\n",
        encoding="utf-8",
    )
    return command_path


def _normalize_param_spec(param_name: str, spec: Any) -> Dict[str, Any]:
    """Normalize a parameter spec from JSON/JSON5 into a dictionary."""
    if isinstance(spec, dict):
        if {"min", "max", "type"}.issubset(spec):
            if str(spec["type"]).lower() in ("bool", "boolean"):
                if type(spec["min"]) is not bool or type(spec["max"]) is not bool or spec["min"] > spec["max"]:
                    raise ValueError(f"Boolean parameter '{param_name}' requires ordered boolean min and max")
            normalized_spec = {
                "min": spec["min"],
                "max": spec["max"],
                "type": str(spec["type"]),
            }
            if "iterations_param" in spec:
                normalized_spec["iterations_param"] = str(spec["iterations_param"])
            if "iterations" in spec:
                normalized_spec["iterations"] = spec["iterations"]
            if "monotone_increasing" in spec:
                normalized_spec["monotone_increasing"] = bool(spec["monotone_increasing"])
            return normalized_spec

        raise ValueError(
            f"Parameter '{param_name}' must define 'min', 'max', and 'type'"
        )

    if isinstance(spec, (list, tuple)) and len(spec) == 3:
        min_value, max_value, param_type = spec
        return _normalize_param_spec(param_name, {
            "min": min_value,
            "max": max_value,
            "type": str(param_type),
        })

    raise ValueError(
        f"Parameter '{param_name}' must be either an object with min/max/type or a 3-item array"
    )


class INIParameterOptimizer:
    """Optimizer for NA6P reconstruction parameters."""

    def __init__(
        self,
        layout_ini: str | None,
        reco_ini_template: str | None,
        metric_function: Callable[[str], float],
        n_events: int = 50000,
        work_dir: str | Path | None = None,
        reco_options: Dict[str, Any] = None,
        simulation_options: Dict[str, Any] = None,
        n_jobs: int = 1,
        save: bool = False,
        objective_directions: tuple[str, ...] = ("maximize",),
    ):
        self.layout_ini = Path(layout_ini).expanduser().resolve() if layout_ini else None
        self.reco_ini_template = (
            Path(reco_ini_template).expanduser().resolve()
            if reco_ini_template else None
        )
        self.metric_function = metric_function
        self.objective_directions = objective_directions
        self.n_events = n_events
        resolved_work_dir = DEFAULT_RESULTS_DIR if work_dir is None else Path(work_dir).expanduser().resolve()
        self.work_dir = resolved_work_dir
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.study_dir = self.work_dir
        self.simulation_dir = self.work_dir
        self.sim_done = False
        # Metrics may use PyROOT plotting globals, which cannot be shared safely
        # by the Optuna worker threads. Reconstruction runs in separate processes.
        self._metric_lock = threading.Lock()
        self.n_jobs = n_jobs
        self.save = save

        default_reco_options = {
            "doMatching": True,
            "doHitsToRecPoints": True,
            "doTrackletVertex": True,
            "doVTTracking": True,
            "doMSTracking": True
        }
        self.reco_options: Dict[str, Any] = dict(default_reco_options)
        
        if reco_options:
            for option_name, option_value in reco_options.items():
                normalized_option_name = str(option_name)
                if normalized_option_name.startswith("--"):
                    normalized_option_name = normalized_option_name[2:]
                self.reco_options[normalized_option_name] = option_value

        default_simulation_options = {
            "generator": '$NA6PROOT_ROOT/share/test/genDimuonBgEvent.C+(1,"Omega")',
            "hook": ""
        }
        self.simulation_options: Dict[str, Any] = dict(default_simulation_options)
        if simulation_options:
            for option_name, option_value in simulation_options.items():
                self.simulation_options[str(option_name)] = option_value

        if self.layout_ini is not None and not self.layout_ini.exists():
            raise FileNotFoundError(f"Layout INI not found: {self.layout_ini}")
        if self.reco_ini_template is not None and not self.reco_ini_template.exists():
            raise FileNotFoundError(
                f"Reco INI template not found: {self.reco_ini_template}"
            )

    @staticmethod
    def _format_cli_option_value(value: Any) -> str:
        if isinstance(value, bool):
            return "true" if value else "false"
        return str(value)

    @staticmethod
    def _sanitize_study_name(study_name: str) -> str:
        safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", study_name).strip("._")
        return safe_name or "na6p_optimization"

    def _create_versioned_study_dir(self, study_name: str) -> Path:
        safe_name = self._sanitize_study_name(study_name)
        study_root = self.work_dir / safe_name
        study_root.mkdir(parents=True, exist_ok=True)

        version = 1
        while (study_root / f"v{version:03d}").exists():
            version += 1

        study_dir = study_root / f"v{version:03d}"
        study_dir.mkdir(parents=True, exist_ok=False)
        return study_dir

    def _get_study_run_dir(self, study_name: str) -> Path:
        safe_name = self._sanitize_study_name(study_name)
        run_dir = self.work_dir / safe_name
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_dir

    @staticmethod
    def _enable_sqlite_wal(db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(str(db_path)) as connection:
            connection.execute("PRAGMA journal_mode=WAL;")
            connection.execute("PRAGMA synchronous=NORMAL;")
            connection.execute("PRAGMA busy_timeout=60000;")
            connection.commit()

    def _prepare_study_storage(
        self, study_name: str, storage: str | None
    ) -> tuple[str | None, str, bool]:
        if storage:
            normalized_storage = storage.strip()
            if normalized_storage.lower().startswith("sqlite:///"):
                db_path = Path(os.path.expanduser(normalized_storage[10:])).resolve()
                self._enable_sqlite_wal(db_path)

            self.study_dir = self._get_study_run_dir(study_name)
            self.simulation_dir = self.study_dir

            return normalized_storage, study_name, True

        study_dir = self._create_versioned_study_dir(study_name)
        self.study_dir = study_dir
        self.simulation_dir = study_dir.parent
        db_path = study_dir / "optuna_study.db"
        self._enable_sqlite_wal(db_path)

        safe_name = self._sanitize_study_name(study_name)
        versioned_study_name = f"{safe_name}_{study_dir.name}"
        sqlite_storage = f"sqlite:///{db_path}"
        return sqlite_storage, versioned_study_name, False

    def run_simulation(self):
        """Run na6psim once (only needs to be done once)."""
        if self.sim_done:
            return

        logger.info("Running simulation (na6psim)...")
        generator = os.path.expandvars(
            str(self.simulation_options.get("generator", ""))
        )
        hook = os.path.expandvars(
            str(self.simulation_options.get("hook", ""))
        )
        cmd = [
            "na6psim_parallel",
            "--workers",
            str(self.n_jobs),
            "--keep-worker-output",
            f"-n{self.n_events}",
            "-g",
            generator,
            *([f"-u{hook}"] if hook else []),
        ]
        if self.layout_ini is not None:
            cmd.extend(["--load-ini", str(self.layout_ini)])
        logger.info("Executing command: %s", " ".join(cmd))
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            cwd=self.simulation_dir,
        )

        if result.returncode != 0:
            failure_details = result.stderr or result.stdout or ""
            log_match = re.search(r"log:\s*(\S+)", failure_details)
            if log_match:
                worker_log = Path(log_match.group(1))
                if worker_log.exists():
                    failure_details += "\nWorker log:\n" + worker_log.read_text(
                        encoding="utf-8", errors="replace"
                    )
            raise RuntimeError(f"Simulation failed:\n{failure_details}")

        kept_worker_match = re.search(r"kept worker output:\s*(\S+)", result.stdout or "")
        if kept_worker_match:
            import shutil as _shutil
            _shutil.rmtree(Path(kept_worker_match.group(1)), ignore_errors=True)

        logger.info("Simulation completed successfully")
        generated_layout = self.simulation_dir / "na6pLayout.ini"
        if not generated_layout.exists():
            raise FileNotFoundError(
                f"na6psim completed but did not create the expected layout: {generated_layout}"
            )
        self.sim_done = True

    def _suggest_param_value(
        self, trial: Trial, param_name: str, spec: Dict[str, Any]
    ) -> Any:
        min_value = spec["min"]
        max_value = spec["max"]
        param_type = str(spec["type"]).lower()

        if param_type in ("bool", "boolean"):
            choices = [value for value in (False, True) if min_value <= value <= max_value]
            return trial.suggest_categorical(param_name, choices)
        if param_type == "float":
            return trial.suggest_float(param_name, float(min_value), float(max_value))
        if param_type == "int":
            return trial.suggest_int(param_name, int(min_value), int(max_value))
        if param_type == "log":
            return trial.suggest_float(
                param_name, float(min_value), float(max_value), log=True
            )

        raise ValueError(f"Unknown parameter type for '{param_name}': {param_type}")

    def _suggest_monotone_increasing_values(
        self,
        trial: Trial,
        param_name: str,
        spec: Dict[str, Any],
        iteration_count: int,
    ) -> Dict[str, Any]:
        """
        Sample `iteration_count` values for `param_name` that are guaranteed to be
        monotonically non-decreasing across iterations.

        Strategy: sample N percentages pct[i] in [0, 1] with FIXED bounds (so that
        all samplers, including CmaEsSampler, work without fallback), then reconstruct
        the actual values as:

            v[0] = min + pct[0] * (max - min)
            v[i] = v[i-1] + pct[i] * (max - v[i-1])   for i >= 1

        Each pct splits the remaining headroom above the previous value, so the
        sequence is always non-decreasing and stays within [min, max].

        The percentage variables are named  <param_name>_pct[i]  and never appear
        in the INI file; only the reconstructed  <param_name>[i]  values do.
        """
        min_val = float(spec["min"])
        max_val = float(spec["max"])
        param_type = str(spec["type"]).lower()

        if param_type not in ("float", "log", "int"):
            raise ValueError(f"Unknown type '{param_type}' for parameter '{param_name}'")

        result: Dict[str, Any] = {}
        prev = min_val

        for i in range(iteration_count):
            pct_name = f"{param_name}_pct[{i}]"
            pct = trial.suggest_float(pct_name, 0.0, 1.0)   # always [0,1] → fixed bounds
            new_val = prev + pct * (max_val - prev)

            if param_type == "int":
                new_val = round(new_val)

            result[f"{param_name}[{i}]"] = new_val
            prev = new_val

        return result

    def update_ini_file(self, params: Dict[str, Any], output_path: Path):
        """Update INI file with new parameter values."""
        if self.reco_ini_template is None:
            output_path.write_text("", encoding="utf-8")
            return

        with open(self.reco_ini_template, "r", encoding="utf-8") as file_handle:
            lines = file_handle.readlines()

        updated_lines = []
        for line in lines:
            stripped_line = line.strip()
            modified = False

            for param_name, param_value in params.items():
                pattern = rf"^({re.escape(param_name)}(?:\[\d+\])?)\s*="
                match = re.match(pattern, stripped_line)
                if match:
                    formatted_value = str(param_value).lower() if isinstance(param_value, bool) else str(param_value)
                    updated_lines.append(f"{match.group(1)}={formatted_value}\n")
                    modified = True
                    break

            if not modified:
                updated_lines.append(line)

        with open(output_path, "w", encoding="utf-8") as file_handle:
            file_handle.writelines(updated_lines)

    def _stage_layout_ini(
        self,
        config_dir: Path,
        input_dir: Path | None,
        output_dir: Path | None,
        file_name: str,
    ) -> Path:
        """Create a layout INI with explicit input/output directories when requested."""
        with open(self.layout_ini, "r", encoding="utf-8") as file_handle:
            lines = file_handle.readlines()

        updated_lines = []
        input_set = input_dir is None
        output_set = output_dir is None
        for line in lines:
            if re.match(r"^\s*input_dir\s*=", line):
                if input_dir is None:
                    updated_lines.append(line)
                else:
                    logger.warning(
                        "Warning: Overriding existing input_dir in layout INI "
                        f"for {config_dir.name} with {input_dir}"
                    )
                    updated_lines.append(f"input_dir={input_dir}\n")
                input_set = True
            elif re.match(r"^\s*output_dir\s*=", line):
                if output_dir is None:
                    updated_lines.append(line)
                else:
                    updated_lines.append(f"output_dir={output_dir}\n")
                output_set = True
            else:
                updated_lines.append(line)

        if not input_set:
            updated_lines.append(f"input_dir={input_dir}\n")
        if not output_set:
            updated_lines.append(f"output_dir={output_dir}\n")

        staged_layout_ini_path = (config_dir / file_name).resolve()
        with open(staged_layout_ini_path, "w", encoding="utf-8") as file_handle:
            file_handle.writelines(updated_lines)

        return staged_layout_ini_path

    def _prepare_trial_inputs(self, trial_dir: Path) -> None:
        """Expose simulation inputs without sharing writable reconstruction files."""
        matching_only = (
            self._format_cli_option_value(self.reco_options["doMatching"]).lower() in {"true", "1"}
            and all(
                self._format_cli_option_value(self.reco_options.get(option, False)).lower()
                in {"false", "0"}
                for option in (
                    "doHitsToRecPoints", "doDigitsToRecPoints", "doTrackletVertex",
                    "doVTTracking", "doMSTracking",
                )
            )
        )
        for trial_file in trial_dir.glob("*.root"):
            # Unlinking a simulation input symlink leaves its source intact.
            trial_file.unlink()

        for simulation_file in self.simulation_dir.iterdir():
            if not simulation_file.is_file():
                continue
            trial_file = trial_dir / simulation_file.name
            if simulation_file.suffix.lower() == ".root":
                if matching_only and simulation_file.name == "TracksMatching.root":
                    continue
                if (
                    matching_only
                    or simulation_file.name in {"MCKine.root", "geometry.root"}
                    or simulation_file.name.startswith(("Hits", "Digits"))
                ):
                    # These files are only read by na6prec and by the metrics.
                    trial_file.symlink_to(simulation_file.resolve())
                else:
                    # Precomputed clusters/tracks can be inputs when a stage is
                    # disabled. Keep a private copy in case na6prec rewrites them.
                    shutil.copy2(simulation_file, trial_file)
            elif simulation_file.suffix.lower() in {".txt", ".dat", ".inp", ".gdml"}:
                # Preserve relative field-map/resource paths from the layout.
                shutil.copy2(simulation_file, trial_file)

    def _prepare_one_time_reco(
        self, options: Dict[str, Any], reuse: bool, workers: int,
    ) -> None:
        """Run prerequisite reconstruction and record its ROOT outputs after success."""
        marker = self.simulation_dir / "one_time_reco.json"
        if reuse and marker.is_file():
            try:
                cached = json.loads(marker.read_text(encoding="utf-8"))
                if not isinstance(cached, list):
                    raise ValueError("Expected a list of cached ROOT files")
                outputs = [self.simulation_dir / name for name in cached]
            except (OSError, ValueError, TypeError):
                outputs = []
            if outputs and all(path.is_file() and path.suffix == ".root" for path in outputs):
                logger.info("Reusing one-time reconstruction from %s", marker)
                if any(path.parent != self.simulation_dir for path in outputs):
                    self._publish_one_time_reco(outputs, marker)
                return
            logger.warning("Incomplete one-time reconstruction cache at %s", marker)

        candidate = self._find_parallel_reconstruction()

        setup_dir = Path(tempfile.mkdtemp(prefix=".one_time_reco-", dir=self.simulation_dir))
        try:
            self._execute_reconstruction(
                self.reco_ini_template, setup_dir, options, workers=workers,
                parallel_script=candidate, parallel_input_dir=self.simulation_dir,
            )
        except optuna.TrialPruned as error:
            raise RuntimeError(
                f"One-time reconstruction failed. See {setup_dir / 'reconstruction.log'}"
            ) from error

        outputs = [
            path for path in sorted(setup_dir.glob("*.root"))
            if path.is_file() and not path.is_symlink()
        ]
        if not outputs:
            raise RuntimeError(f"One-time reconstruction produced no ROOT files. See {setup_dir}")
        self._publish_one_time_reco(outputs, marker)
        for path in setup_dir.iterdir():
            if path.is_symlink():
                path.unlink()

    @staticmethod
    def _find_parallel_reconstruction() -> Path:
        candidate = shutil.which("na6prec_parallel") or shutil.which("na6prec_parallel.py")
        if candidate is None and (root := os.environ.get("NA6PROOT_ROOT")):
            for path in (
                Path(root) / "bin" / "na6prec_parallel",
                Path(root) / "scripts" / "na6prec_parallel.py",
            ):
                if path.is_file():
                    candidate = str(path)
                    break
        if candidate is None:
            raise FileNotFoundError("na6prec_parallel was not found. Load the NA6P environment.")

        return Path(candidate).resolve()

    def _publish_one_time_reco(self, outputs: list[Path], marker: Path) -> None:
        """Publish merged files next to the simulation inputs, then mark completion."""
        marker.unlink(missing_ok=True)
        for path in outputs:
            destination = self.simulation_dir / path.name
            if path != destination:
                path.replace(destination)
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", prefix=".one_time_reco-", dir=self.simulation_dir,
            delete=False,
        ) as temporary:
            json.dump([path.name for path in outputs], temporary, indent=2)
            temporary.write("\n")
        Path(temporary.name).replace(marker)

    def run_reconstruction(
        self, reco_ini: Path, trial_dir: Path, workers: int = 1,
        parallel_script: Path | None = None,
    ) -> float:
        """Run reconstruction in a private working directory for this trial."""
        trial_dir = trial_dir.resolve()
        trial_dir.mkdir(parents=True, exist_ok=True)
        self._prepare_trial_inputs(trial_dir)
        self._execute_reconstruction(
            reco_ini if self.reco_ini_template is not None else None,
            trial_dir, self.reco_options, workers, parallel_script,
        )
        return self._evaluate_trial(trial_dir)

    def _execute_reconstruction(
        self, reco_ini: Path | None, trial_dir: Path, options: Dict[str, Any],
        workers: int = 1, parallel_script: Path | None = None,
        parallel_input_dir: Path | None = None,
    ) -> None:
        generated_layout = self.simulation_dir / "na6pLayout.ini"
        if not generated_layout.exists():
            raise FileNotFoundError(
                f"Generated simulation layout not found: {generated_layout}. "
                "Run the simulation before reconstruction."
            )

        input_config = "none" if parallel_input_dir is not None else str(trial_dir)
        cmd = [
            "na6prec",
            f"-l{self.n_events}",
            "--load-ini",
            str(generated_layout),
            "--configKeyValues",
            f"keyval.input_dir={input_config};keyval.output_dir={trial_dir}",
        ]

        if reco_ini is not None:
            cmd[2:2] = ["--load-recoparam", str(Path(reco_ini).resolve())]

        for option_name, option_value in options.items():
            cmd.extend(
                [f"--{option_name.removeprefix('--')}", self._format_cli_option_value(option_value)]
            )

        if workers < 1:
            raise ValueError("workers must be positive")
        if parallel_script is not None:
            event_args = [] if self.n_events == -1 else ["-n", str(self.n_events)]
            cmd = [sys.executable, str(parallel_script), "--workers", str(workers),
                   "--keep-worker-output", "--input-dir", str(parallel_input_dir or trial_dir),
                   *event_args, *cmd[2:]]

        logger.info("Running reconstruction in %s...", trial_dir)
        reconstruction_start = time.perf_counter()
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            cwd=trial_dir,
        )
        if parallel_script is not None and result.returncode == 0:
            # The parallel wrapper captures stage logs separately. Preserve their
            # total CPU time for metrics that read `CP time` from stdout.log.
            kept = re.search(r"kept worker output:\s*(\S+)", result.stdout or "")
            if kept:
                worker_root = Path(kept.group(1))
                cpu_time = 0.0
                for worker_log in worker_root.rglob("na6prec.log"):
                    cpu_time += sum(float(value) for value in re.findall(
                        r"CP time\s+([0-9.]+)", worker_log.read_text(errors="replace")
                    ))
                cpu_time += sum(float(value) for value in re.findall(
                    r"CP time\s+([0-9.]+)", result.stdout or ""
                ))
                result.stdout = f"CP time {cpu_time:.6f}\n" + (result.stdout or "")
                shutil.rmtree(worker_root)
        logger.info(
            "Reconstruction in %s completed in %.3fs",
            trial_dir, time.perf_counter() - reconstruction_start,
        )

        command_log_path = trial_dir / "command.log"
        stdout_log_path = trial_dir / "stdout.log"
        stderr_log_path = trial_dir / "stderr.log"
        reconstruction_log_path = trial_dir / "reconstruction.log"
        command = shlex.join(cmd)

        command_log_path.write_text(command + "\n", encoding="utf-8")
        stdout_log_path.write_text(result.stdout or "", encoding="utf-8")
        stderr_log_path.write_text(result.stderr or "", encoding="utf-8")
        reconstruction_log_path.write_text(
            "[COMMAND]\n"
            + command
            + "\n\n"
            + "[RETURN_CODE]\n"
            + f"{result.returncode}\n\n"
            + "[STDOUT]\n"
            + (result.stdout or "")
            + "\n\n"
            + "[STDERR]\n"
            + (result.stderr or ""),
            encoding="utf-8",
        )

        if result.returncode != 0:
            if result.stdout:
                logger.error("Reconstruction output:\n%s", result.stdout)
            if result.stderr:
                logger.error("Reconstruction failed:\n%s", result.stderr)
            else:
                logger.error("Reconstruction failed with no stderr output.")
            raise optuna.TrialPruned()

    def _evaluate_trial(self, trial_dir: Path) -> Any:
        try:
            wait_start = time.perf_counter()
            with self._metric_lock:
                metric_start = time.perf_counter()
                metric = self.metric_function(str(trial_dir))
                values = metric if isinstance(metric, (tuple, list)) else (metric,)
                if len(values) != len(self.objective_directions):
                    raise ValueError(
                        f"Metric returned {len(values)} value(s), but declares "
                        f"{len(self.objective_directions)} objective(s)"
                    )
                logger.info(
                    "Metric evaluation in %s completed in %.3fs (waited %.3fs)",
                    trial_dir, time.perf_counter() - metric_start,
                    metric_start - wait_start,
                )
        except Exception as error:
            logger.exception("Metric evaluation failed for %s: %s", trial_dir, error)
            raise optuna.TrialPruned()
        finally:
            if self.save:
                for trial_file in trial_dir.glob("*.root"):
                    trial_file.unlink()
                logger.debug("Removed ROOT files from %s", trial_dir)

        logger.info("Metric value: %s", metric)
        return metric

    def objective(self, trial: Trial, param_config: Dict[str, Any]) -> float:
        """Objective function for Optuna."""
        trials_dir = self.study_dir / "trials"
        trials_dir.mkdir(parents=True, exist_ok=True)
        trial_dir = trials_dir / f"trial_{trial.number}"
        trial_dir.mkdir(exist_ok=True)

        params: Dict[str, Any] = {}
        scalar_params = param_config.get("scalar", {})
        iterated_params = param_config.get("iterated", {})

        for param_name, spec in scalar_params.items():
            params[param_name] = self._suggest_param_value(trial, param_name, spec)

        for param_name, spec in iterated_params.items():
            if "iterations_param" in spec:
                iterations_param = spec["iterations_param"]
                if iterations_param not in params:
                    raise ValueError(
                        f"Iterated parameter '{param_name}' depends on missing count parameter '{iterations_param}'"
                    )
                iteration_count = int(params[iterations_param])
            elif "iterations" in spec:
                iteration_count = int(spec["iterations"])
            else:
                raise ValueError(
                    f"Iterated parameter '{param_name}' must define either 'iterations_param' or 'iterations'"
                )

            if iteration_count < 0:
                raise ValueError(
                    f"Iteration count for '{param_name}' must be non-negative"
                )

            # Configure monotonicity independently for each parameter in the
            # JSON/JSON5 parameter specification.
            use_monotone = bool(spec.get("monotone_increasing", False))

            if use_monotone:
                indexed_params = self._suggest_monotone_increasing_values(
                    trial, param_name, spec, iteration_count
                )
                params.update(indexed_params)
            else:
                for index in range(iteration_count):
                    indexed_name = f"{param_name}[{index}]"
                    params[indexed_name] = self._suggest_param_value(
                        trial, indexed_name, spec
                    )

        trial_reco_ini = trial_dir / "reco_params.ini"
        self.update_ini_file(params, trial_reco_ini)

        # Store the fully reconstructed params (with param[i] keys, not _pct/_delta
        # internals) as a user attribute so we can recover them for the best trial
        # without having to re-run the sampling logic.
        import json as _json
        trial.set_user_attr("reconstructed_params", _json.dumps(
            {k: float(v) if not isinstance(v, int) else v for k, v in params.items()}
        ))

        try:
            metric = self.run_reconstruction(trial_reco_ini, trial_dir)
            return metric
        finally:
            pass

    def optimize(
        self,
        param_config: Dict[str, Any],
        n_trials: int = 100,
        study_name: str = "na6p_optimization",
        storage: str = None,
        n_jobs: int = 1,
        skip_simulation: bool = False,
        sampler_name: str = "tpe",
        directions: list[str] = None,
        run_default: bool = False,
    ) -> optuna.Study:
        """Run the optimization.

        Args:
            sampler_name: Which Optuna sampler to use. Choices:
                - "tpe"  (default) — TPESampler, handles dynamic search spaces well.
                - "cmaes"          — CmaEsSampler, good for continuous spaces; requires
                                     parameters marked monotone_increasing in the
                                     JSON (fixed [0,1] bounds) to avoid
                                     independent-sampling fallback warnings.
                - "random"         — RandomSampler, useful as a baseline.
                - "nsga2"          — NSGAIISampler (multi-objective capable).
        """
        effective_storage, effective_study_name, load_if_exists = (
            self._prepare_study_storage(study_name, storage)
        )
        if (
            skip_simulation
            and not (self.simulation_dir / "na6pLayout.ini").is_file()
            and (self.work_dir / "na6pLayout.ini").is_file()
        ):
            self.simulation_dir = self.work_dir
        logger.info("Study directory: %s", self.study_dir)
        logger.info("Simulation directory: %s", self.simulation_dir)
        if effective_storage and effective_storage.lower().startswith("sqlite:///"):
            logger.info("Study storage: %s (WAL mode)", effective_storage)

        if not skip_simulation:
            if not self.sim_done:
                (self.simulation_dir / "one_time_reco.json").unlink(missing_ok=True)
            self.run_simulation()

        if options := param_config.get("one_time_reco"):
            self._prepare_one_time_reco(options, reuse=skip_simulation, workers=n_jobs)

        self.default_values = None
        if run_default:
            default_dir = self.work_dir / "default_reconstruction"
            default_dir.mkdir(parents=True, exist_ok=True)
            self._prepare_trial_inputs(default_dir)
            try:
                self._execute_reconstruction(
                    None, default_dir, self.reco_options, workers=n_jobs,
                    parallel_script=self._find_parallel_reconstruction(),
                )
                metric = self._evaluate_trial(default_dir)
            except optuna.TrialPruned as error:
                raise RuntimeError(f"Default reconstruction failed; see {default_dir}") from error
            self.default_values = tuple(metric) if isinstance(metric, (tuple, list)) else (metric,)
            (default_dir / "metrics.json").write_text(
                json.dumps(self.default_values, indent=2) + "\n", encoding="utf-8"
            )

        sampler_name = sampler_name.lower()
        if sampler_name == "tpe":
            sampler = optuna.samplers.TPESampler(
                multivariate=True,
                group=True,
                seed=42,
                constant_liar=True,
            )
        elif sampler_name == "cmaes":
            sampler = optuna.samplers.CmaEsSampler(
                seed=42,
                warn_independent_sampling=False,
                restart_strategy="ipop",
            )
        elif sampler_name == "random":
            sampler = optuna.samplers.RandomSampler(seed=42)
        elif sampler_name == "nsga2":
            sampler = optuna.samplers.NSGAIISampler(seed=42)
        else:
            raise ValueError(
                f"Unknown sampler '{sampler_name}'. Choose from: tpe, cmaes, random, nsga2"
            )

        is_multi = directions is not None and len(directions) > 1
        study = optuna.create_study(
            study_name=effective_study_name,
            direction=directions[0] if not is_multi else None,
            directions=directions if is_multi else None,
            storage=effective_storage,
            load_if_exists=load_if_exists,
            sampler=sampler,
        )

        study.optimize(
            lambda trial: self.objective(trial, param_config),
            n_trials=n_trials,
            show_progress_bar=True,
            n_jobs=n_jobs,
        )

        return study

def main():
    parser = argparse.ArgumentParser(
        description="Optimize NA6P reconstruction parameters using Optuna"
    )
    parser.add_argument(
        "--layout-ini", "-l", default=None,
        help="Optional path to layout INI file (otherwise na6psim uses its defaults)",
    )
    parser.add_argument(
        "--reco-ini", "-r", default=None,
        help="Optional path to reconstruction parameter INI file (otherwise na6prec uses its defaults)",
    )
    parser.add_argument(
        "--n-trials", "-t", type=int, default=10,
        help="Number of optimization trials (default: 10)",
    )
    parser.add_argument(
        "--n-events", "-n", type=int, default=100,
        help="Number of simulation events (default: 100)",
    )
    parser.add_argument(
        "--work-dir", "-d", default=str(DEFAULT_RESULTS_DIR),
        help="Working directory (default: <repo>/results)",
    )
    parser.add_argument(
        "--study-name", default="na6p_optimization",
        help="Optuna study name (default: na6p_optimization)",
    )
    parser.add_argument(
        "--param-ranges", "-p", default="params/param_ranges.json",
        help="Path to parameter ranges config file (default: params/param_ranges.json)",
    )
    parser.add_argument(
        "--metric-module", "-m", default="metrics/example_metric_function.py",
        help="Path to Python module defining 'metric_function' (default: metrics/example_metric_function.py)",
    )
    parser.add_argument(
        "--storage",
        help="Optional Optuna storage URL (e.g., sqlite:///optuna.db)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug-level logging",
    )
    parser.add_argument(
        "--skip-simulation", "-s", action="store_true",
        help="Reuse existing simulation data and any completed one_time_reco cache",
    )
    parser.add_argument(
        "--n-jobs", "-j", type=int, default=1,
        help="Number of parallel jobs for optimization (default: 1)",
    )
    parser.add_argument(
        "--sampler",
        default="tpe",
        choices=["tpe", "cmaes", "random", "nsga2"],
        help=(
            "Optuna sampler to use (default: tpe). "
            "Use 'cmaes' with parameters marked 'monotone_increasing' in the JSON: "
            "the fixed [0,1] percentage encoding avoids dynamic-search-space warnings."
        ),
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="Delete ROOT files from each trial directory after metric evaluation",
    )

    parser.add_argument(
        "--run-default", action="store_true",
        help="Run default reconstruction for comparison in <work-dir>/default_reconstruction",
    )
    args = parser.parse_args()
    log_level = logging.DEBUG if args.verbose else logging.INFO
    setup_logging(log_level=log_level)

    param_config = load_param_ranges(args.param_ranges)
    metric_func, objectives, obj_names = load_metric_function(args.metric_module)

    optimizer = INIParameterOptimizer(
        layout_ini=args.layout_ini,
        reco_ini_template=args.reco_ini,
        metric_function=metric_func,
        n_events=args.n_events,
        work_dir=args.work_dir,
        reco_options=param_config.get("reco_options", {}),
        simulation_options=param_config.get("simulation_options", {}),
        n_jobs=args.n_jobs,
        save=args.save,
        objective_directions=objectives,
    )

    study = optimizer.optimize(
        param_config=param_config,
        n_trials=args.n_trials,
        study_name=args.study_name,
        storage=args.storage,
        n_jobs=args.n_jobs,
        skip_simulation=args.skip_simulation,
        sampler_name=args.sampler,
        directions=objectives,
        run_default=args.run_default,
    )
    output_dir = optimizer.study_dir
    command_path = save_run_command(output_dir, args)
    logger.info("Run command and settings saved to: %s", command_path)

    logger.info("\n%s", "=" * 80)
    logger.info("OPTIMIZATION COMPLETE")
    logger.info("%s", "=" * 80)

    is_multi = len(objectives) > 1
    pareto = study.best_trials
    summary_path = output_dir / "pareto_summary.csv"
    save_pareto_summary(pareto, obj_names, summary_path)
    logger.info("Pareto summary saved to: %s", summary_path)

    if is_multi:
        if not pareto:
            logger.warning("No completed trials found. All trials were pruned or failed.")
            return
        logger.info("Pareto front: %s non-dominated solutions", len(pareto))
        for t in pareto:
            vals = ", ".join(f"{n}={v:.6f}" for n, v in zip(obj_names, t.values))
            logger.info("  Trial %s: %s", t.number, vals)
            reconstructed = json.loads(t.user_attrs.get("reconstructed_params", "{}"))
            best_ini = output_dir / f"best_reco_params_pareto_{t.number}.ini"
            optimizer.update_ini_file(reconstructed or t.params, best_ini)
            logger.info("    Saved to: %s", best_ini)
    else:
        if not study.best_trials:
            logger.warning("No completed trials found. All trials were pruned or failed.")
            return
        best_trial = study.best_trial
        logger.info("Best trial: %s", best_trial.number)
        logger.info("Best metric value: %.6f", study.best_value)
        reconstructed = json.loads(best_trial.user_attrs.get("reconstructed_params", "{}"))
        best_ini_params = reconstructed or study.best_params
        logger.info("Best parameters (reconstructed):")
        for param, value in best_ini_params.items():
            logger.info("  %s: %s", param, value)
        best_ini = output_dir / "best_reco_params.ini"
        optimizer.update_ini_file(best_ini_params, best_ini)
        logger.info("Best parameters saved to: %s", best_ini)

    if is_multi:
        if len(obj_names) == 2:
            ax = optuna.visualization.matplotlib.plot_pareto_front(
                study, target_names=obj_names
            )
            front = sorted((trial.values[0], trial.values[1]) for trial in pareto)
            if len(front) > 1:
                ax.plot(
                    [x for x, _ in front],
                    [y for _, y in front],
                    color="tab:red",
                    linewidth=1.5,
                    label="Pareto front",
                )
                ax.legend()
            if optimizer.default_values is not None:
                ax.scatter(*optimizer.default_values, marker="*", s=200, color="gold",
                           edgecolors="black", label="Default settings", zorder=5)
                ax.legend()
            fig = ax.get_figure()
            fig.savefig(output_dir / "pareto_front.png", dpi=150, bbox_inches="tight")
            plt.close(fig)
            logger.info("Pareto front saved to: %s/pareto_front.png", output_dir)
        elif len(obj_names) >= 3:
            completed = study.get_trials(
                deepcopy=False, states=(TrialState.COMPLETE,)
            )
            for indices in combinations(range(len(obj_names)), 3):
                fig = plt.figure(figsize=(14, 10))
                ax = fig.add_subplot(2, 2, 1, projection="3d")
                ax.scatter(
                    *([trial.values[i] for trial in completed] for i in indices),
                    color="lightgray", alpha=0.6, label="Completed trials",
                )
                ax.scatter(
                    *([trial.values[i] for trial in pareto] for i in indices),
                    color="tab:blue", label="Pareto solutions",
                )
                if optimizer.default_values is not None:
                    ax.scatter(*(optimizer.default_values[i] for i in indices),
                               marker="*", s=200, color="gold", edgecolors="black",
                               label="Default settings")
                ax.set_xlabel(obj_names[indices[0]])
                ax.set_ylabel(obj_names[indices[1]])
                ax.set_zlabel(obj_names[indices[2]])
                ax.legend()

                for panel, (x_index, y_index) in enumerate(combinations(indices, 2), 2):
                    projection = fig.add_subplot(2, 2, panel)
                    projection.scatter(
                        [trial.values[x_index] for trial in completed],
                        [trial.values[y_index] for trial in completed],
                        color="lightgray", alpha=0.6,
                    )
                    front = sorted(
                        (trial.values[x_index], trial.values[y_index])
                        for trial in pareto
                    )
                    if len(front) > 1:
                        projection.plot(
                            [x for x, _ in front], [y for _, y in front],
                            color="tab:red", linewidth=1.5,
                        )
                    projection.scatter(
                        [x for x, _ in front], [y for _, y in front],
                        color="tab:blue", zorder=3,
                    )
                    if optimizer.default_values is not None:
                        projection.scatter(optimizer.default_values[x_index], optimizer.default_values[y_index],
                                           marker="*", s=200, color="gold", edgecolors="black", zorder=5)
                    projection.set_xlabel(obj_names[x_index])
                    projection.set_ylabel(obj_names[y_index])
                    projection.grid(alpha=0.2)

                fig.tight_layout()
                filename = (
                    "pareto_front_3d.png" if len(obj_names) == 3 else
                    f"pareto_front_3d_{'_'.join(map(str, indices))}.png"
                )
                fig.savefig(output_dir / filename, dpi=150, bbox_inches="tight")
                plt.close(fig)
                logger.info("Pareto projection saved to: %s/%s", output_dir, filename)

            for x_index, y_index in combinations(range(len(obj_names)), 2):
                fig, ax = plt.subplots(figsize=(8, 6))
                ax.scatter(
                    [trial.values[x_index] for trial in completed],
                    [trial.values[y_index] for trial in completed],
                    color="lightgray", alpha=0.6, label="Completed trials",
                )
                front = sorted(
                    (trial.values[x_index], trial.values[y_index]) for trial in pareto
                )
                if len(front) > 1:
                    ax.plot(
                        [x for x, _ in front], [y for _, y in front],
                        color="tab:red", linewidth=1.5,
                        label="Projected Pareto set",
                    )
                ax.scatter(
                    [x for x, _ in front], [y for _, y in front],
                    color="tab:blue", zorder=3,
                    label="Pareto solutions" if len(front) == 1 else None,
                )
                if optimizer.default_values is not None:
                    ax.scatter(optimizer.default_values[x_index], optimizer.default_values[y_index],
                               marker="*", s=200, color="gold", edgecolors="black",
                               label="Default settings", zorder=5)
                ax.set_xlabel(obj_names[x_index])
                ax.set_ylabel(obj_names[y_index])
                ax.legend()
                filename = f"pareto_front_{x_index}_{y_index}.png"
                fig.savefig(output_dir / filename, dpi=150, bbox_inches="tight")
                plt.close(fig)
                logger.info("Pareto projection saved to: %s/%s", output_dir, filename)

        for i, obj_name in enumerate(obj_names):
            target_fn = lambda t, i=i: t.values[i]

            ax = optuna.visualization.matplotlib.plot_optimization_history(
                study, target=target_fn, target_name=obj_name
            )
            fig = ax.get_figure()
            fig.set_size_inches(12, 6)
            plt.tight_layout()
            fig.savefig(
                output_dir / f"optimization_history_{obj_name}.png",
                dpi=150, bbox_inches="tight",
            )
            plt.close(fig)

            ax = optuna.visualization.matplotlib.plot_param_importances(
                study, target=target_fn, target_name=obj_name
            )
            fig = ax.get_figure()
            fig.set_size_inches(12, max(6, len(study.best_trials[0].params) * 0.3))
            plt.tight_layout()
            fig.savefig(
                output_dir / f"param_importances_{obj_name}.png",
                dpi=150, bbox_inches="tight",
            )
            plt.close(fig)

        logger.info("Per-objective plots saved to: %s/", output_dir)

    else:
        ax = optuna.visualization.matplotlib.plot_optimization_history(study)
        fig = ax.get_figure()
        fig.set_size_inches(12, 6)
        plt.tight_layout()
        fig.savefig(
            output_dir / "optimization_history.png", dpi=150, bbox_inches="tight"
        )
        plt.close(fig)
        logger.info("Optimization history saved to: %s/optimization_history.png", output_dir)

        ax = optuna.visualization.matplotlib.plot_param_importances(study)
        fig = ax.get_figure()
        fig.set_size_inches(12, max(6, len(study.best_params) * 0.3))
        plt.tight_layout()
        fig.savefig(
            output_dir / "param_importances.png", dpi=150, bbox_inches="tight"
        )
        plt.close(fig)
        logger.info("Parameter importances saved to: %s/param_importances.png", output_dir)


if __name__ == "__main__":
    main()
