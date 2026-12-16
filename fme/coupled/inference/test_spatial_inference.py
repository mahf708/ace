"""Spatially parallel coupled inference produces the same outputs as a serial
one.

Run under torchrun with the model backend, e.g. (H, W) in (2, 1), (1, 2),
(2, 2), without data parallelism (which coupled inference does not support
with spatial parallelism). The atmosphere runs on each rank's tile of the
grid, the ocean (here a 3x3 convolution, which a spatial split would get wrong
at the tile edges) on the global grid on every rank. Each test runs a serial
reference in-process on the root rank (under
``Distributed.force_non_distributed``) and the same run on every rank, then
compares on the root every netCDF file written (the ocean's and the
atmosphere's data writers' files, initial conditions, restarts and reduced
diagnostics) and every logged metric and image.
"""

import copy
import dataclasses
import datetime
import pathlib
from collections.abc import Callable

import numpy as np
import pytest
import torch
import xarray as xr
import yaml

from fme.ace.inference.data_writer import DataWriterConfig
from fme.ace.testing.spatial import (
    assert_logs_close,
    assert_netcdf_files_close,
    shared_dir,
)
from fme.core.coordinates import NullVerticalCoordinate
from fme.core.dataset.merged import MergeNoConcatDatasetConfig
from fme.core.dataset.schedule import IntSchedule
from fme.core.dataset.testing import (
    SURFACE_EXCHANGE_OCEAN_NAMES,
    write_surface_exchange_netcdfs,
)
from fme.core.dataset.xarray import XarrayDataConfig, XarrayDataset
from fme.core.distributed import Distributed
from fme.core.logging_utils import LoggingConfig
from fme.core.registry.module import ModuleSelector
from fme.core.testing import mock_wandb
from fme.core.timing import GlobalTimer
from fme.coupled.aggregator import InferenceEvaluatorAggregatorConfig
from fme.coupled.data_loading.config import CoupledDatasetWithOptionalOceanConfig
from fme.coupled.data_loading.data_typing import (
    CoupledHorizontalCoordinates,
    CoupledVerticalCoordinate,
)
from fme.coupled.data_loading.inference import (
    InferenceDataLoaderConfig,
    InferenceInitialConditionIndices,
)
from fme.coupled.inference.data_writer import CoupledDataWriterConfig
from fme.coupled.inference.evaluator import (
    InferenceEvaluatorConfig,
    run_evaluator_from_config,
)
from fme.coupled.inference.inference import main as inference_main
from fme.coupled.stepper import CoupledOceanFractionConfig
from fme.coupled.test_stepper import CoupledDatasetInfoBuilder, get_stepper_config

# 9 latitudes and 8 longitudes split unevenly over 2 tiles
N_LAT = 9
N_LON = 8
WINDOW_HOURS = 24
ATMOSPHERE_HOURS = 6
N_WINDOWS = 8
N_COUPLED_STEPS = 2
N_IC = 2
# atmosphere outputs the ocean takes as window means; several, as their order
# (from sets) differs between processes
FLUXES = ["FLDS", "FSNS", "LHFLX", "SHFLX"]
ATMOSPHERE_IN = ["TS", "FLDS", "LANDFRAC", "OCNFRAC", "ICEFRAC"]
ATMOSPHERE_OUT = ["TS", *FLUXES]
OCEAN_IN = SURFACE_EXCHANGE_OCEAN_NAMES + ["hfds", "o_forcing", *FLUXES]
OCEAN_OUT = SURFACE_EXCHANGE_OCEAN_NAMES
# differ between runs
IGNORED_LOGS = ("total_steps_per_second",)


class PointwiseAtmosphere(torch.nn.Module):
    """A pointwise (1x1 convolution) atmosphere, which runs on spatial
    tiles."""

    def __init__(self):
        super().__init__()
        generator = torch.Generator().manual_seed(0)
        self.weight = torch.nn.Parameter(
            0.3
            * torch.randn(len(ATMOSPHERE_OUT), len(ATMOSPHERE_IN), generator=generator)
        )

    def forward(self, x):
        return x[:, : len(ATMOSPHERE_OUT)] + torch.einsum(
            "oi,bihw->bohw", self.weight, x
        )


class ConvolutionalOcean(torch.nn.Module):
    """A 3x3 convolution, which needs the neighbors of every cell."""

    def __init__(self):
        super().__init__()
        generator = torch.Generator().manual_seed(1)
        self.weight = torch.nn.Parameter(
            0.1 * torch.randn(len(OCEAN_OUT), len(OCEAN_IN), 3, 3, generator=generator)
        )

    def forward(self, x):
        x = torch.nan_to_num(x)
        update = torch.nn.functional.conv2d(x, self.weight, padding=1)
        return x[:, : len(OCEAN_OUT)] + update


@dataclasses.dataclass
class _Data:
    ocean: MergeNoConcatDatasetConfig
    atmosphere: XarrayDataConfig
    ocean_files: XarrayDataConfig  # without the land fraction


def _write_data(path: pathlib.Path) -> _Data:
    data = write_surface_exchange_netcdfs(
        path,
        n_windows=N_WINDOWS,
        window_hours=WINDOW_HOURS,
        atmosphere_hours=ATMOSPHERE_HOURS,
        atmosphere_names=FLUXES,
        n_lat=N_LAT,
        n_lon=N_LON,
    )
    # the ocean takes the (static) land fraction at its own times, and a
    # forcing of its own
    (path / "land").mkdir()
    with (
        xr.open_dataset(path / "ocean" / "data_000.nc", decode_times=False) as ocean,
        xr.open_dataset(
            path / "atmosphere" / "data_000.nc", decode_times=False
        ) as atmosphere,
    ):
        land = atmosphere["LANDFRAC"].isel(time=0).drop_vars("time")
        forcing = np.random.default_rng(2).normal(size=ocean["sst"].shape)
        xr.Dataset(
            {
                "LANDFRAC": land.expand_dims(time=ocean.sizes["time"]),
                "o_forcing": (ocean["sst"].dims, forcing.astype(np.float32)),
                "time_bnds": ocean["time_bnds"],
            },
            coords={"time": ocean["time"]},
        ).to_netcdf(path / "land" / "data.nc")
    return _Data(
        ocean=MergeNoConcatDatasetConfig(
            merge=[
                data.ocean.config,
                XarrayDataConfig(data_path=str(path / "land")),
            ]
        ),
        atmosphere=data.atmosphere.config,
        ocean_files=data.ocean.config,
    )


def _save_stepper(path: pathlib.Path, data: _Data):
    ocean = XarrayDataset(
        data.ocean_files, SURFACE_EXCHANGE_OCEAN_NAMES, IntSchedule.from_constant(1)
    )
    config = get_stepper_config(
        ocean_in_names=OCEAN_IN,
        ocean_out_names=OCEAN_OUT,
        atmosphere_in_names=ATMOSPHERE_IN,
        atmosphere_out_names=ATMOSPHERE_OUT,
        sfc_temp_name_in_atmosphere_data="TS",
        ocean_fraction_name="OCNFRAC",
        ocean_builder=ModuleSelector(
            type="prebuilt", config={"module": ConvolutionalOcean()}
        ),
        atmosphere_builder=ModuleSelector(
            type="prebuilt", config={"module": PointwiseAtmosphere()}
        ),
        ocean_timedelta=f"{WINDOW_HOURS}h",
        atmosphere_timedelta=f"{ATMOSPHERE_HOURS}h",
        ocean_fraction_prediction=CoupledOceanFractionConfig(
            sea_ice_fraction_name="ocean_sea_ice_fraction",
            land_fraction_name="LANDFRAC",
            sea_ice_fraction_name_in_atmosphere="ICEFRAC",
            land_off_ocean_mask=True,
        ),
        ocean_next_step_forcing_names=["hfds", *FLUXES],
        atmosphere_sea_surface_temperature_name="sst",
        ocean_forcings_from_atmosphere={"hfds": {"FLDS": 1.0, "TS": -0.5}},
    )
    config.ocean_forcings_from_atmosphere_offsets = {"hfds": 0.25}
    horizontal = ocean.properties.horizontal_coordinates
    stepper = config.get_stepper(
        CoupledDatasetInfoBuilder(
            vcoord=CoupledVerticalCoordinate(
                ocean=NullVerticalCoordinate(), atmosphere=NullVerticalCoordinate()
            ),
            hcoord=CoupledHorizontalCoordinates(
                ocean=horizontal, atmosphere=horizontal
            ),
            ocean_timestep=datetime.timedelta(hours=WINDOW_HOURS),
            atmos_timestep=datetime.timedelta(hours=ATMOSPHERE_HOURS),
            ocean_spatial_mask_provider=ocean.properties.spatial_mask_provider,
        ).dataset_info
    )
    torch.save({"stepper": stepper.get_state()}, path)


def _run_serial_and_parallel(
    path: pathlib.Path, run: Callable[[pathlib.Path], None], monkeypatch
) -> tuple[list[dict], list[dict]]:
    """``run`` serially on the root into path/serial, then on every rank into
    path/parallel, recording the logs of each (but not the timings, which
    differ between runs).
    """
    monkeypatch.setattr(GlobalTimer, "get_durations", lambda self: {})
    dist = Distributed.get_instance()
    serial_logs: list[dict] = []
    if dist.is_root():
        with Distributed.force_non_distributed(), mock_wandb() as wandb:
            wandb.configure(log_to_wandb=True)
            with torch.no_grad():
                run(path / "serial")
            serial_logs = wandb.get_logs()
    dist.barrier()
    with mock_wandb() as wandb:
        wandb.configure(log_to_wandb=True)
        with torch.no_grad():
            run(path / "parallel")
        parallel_logs = wandb.get_logs()
    dist.barrier()
    return serial_logs, parallel_logs


def _data_writer_config() -> CoupledDataWriterConfig:
    return CoupledDataWriterConfig(
        ocean=DataWriterConfig(save_prediction_files=True, save_monthly_files=True),
        atmosphere=DataWriterConfig(
            save_prediction_files=True, save_monthly_files=True
        ),
    )


def _setup(tmp_path: pathlib.Path) -> tuple[pathlib.Path, _Data]:
    if Distributed.get_instance().total_data_parallel_ranks > 1:
        pytest.skip("coupled inference does not support data parallelism")
    dist = Distributed.get_instance()
    path = shared_dir(tmp_path)
    data: _Data | None = None
    if dist.is_root():
        with Distributed.force_non_distributed():
            data = _write_data(path / "data")
            _save_stepper(path / "stepper.pt", data)
    return path, dist.scatter_object(data)


def _evaluator_config(
    experiment_dir: pathlib.Path,
    path: pathlib.Path,
    data: _Data,
    n_coupled_steps: int = N_COUPLED_STEPS,
    n_initial_conditions: int = N_IC,
    log_to_wandb: bool = True,
) -> InferenceEvaluatorConfig:
    return InferenceEvaluatorConfig(
        experiment_dir=str(experiment_dir),
        n_coupled_steps=n_coupled_steps,
        checkpoint_path=str(path / "stepper.pt"),
        logging=LoggingConfig(
            log_to_screen=False, log_to_file=False, log_to_wandb=log_to_wandb
        ),
        loader=InferenceDataLoaderConfig(
            dataset=CoupledDatasetWithOptionalOceanConfig(
                # the loader updates the atmosphere's subset in place
                ocean=copy.deepcopy(data.ocean),
                atmosphere=copy.deepcopy(data.atmosphere),
            ),
            start_indices=InferenceInitialConditionIndices(
                first=0, n_initial_conditions=n_initial_conditions, interval=1
            ),
        ),
        data_writer=_data_writer_config(),
        aggregator=InferenceEvaluatorAggregatorConfig(log_video=True),
        seed=0,
    )


@pytest.mark.parallel
def test_coupled_evaluator_matches_serial(tmp_path, monkeypatch):
    path, data = _setup(tmp_path)

    def run(experiment_dir: pathlib.Path):
        run_evaluator_from_config(_evaluator_config(experiment_dir, path, data))

    serial_logs, parallel_logs = _run_serial_and_parallel(path, run, monkeypatch)
    if not Distributed.get_instance().is_root():
        return
    summary = serial_logs[-1]
    for key in ("time_mean/gen_map/sst", "time_mean/gen_map/TS", "video/TS"):
        assert f"inference/{key}" in summary, key
    for component in ("ocean", "atmosphere"):
        for name in ("autoregressive_predictions.nc", "restart.nc"):
            assert (path / "serial" / component / name).exists()
    assert_logs_close(serial_logs, parallel_logs, ignore=IGNORED_LOGS)
    assert_netcdf_files_close(path / "serial", path / "parallel")


@pytest.mark.parallel
def test_coupled_segmented_inference_matches_serial(tmp_path, monkeypatch):
    """Initial conditions read from files hold the global fields, including
    the atmosphere's unprescribed surface temperature in its stepper state;
    each segment restarts from the restart files of the previous one."""
    path, data = _setup(tmp_path)
    ic_run = path / "ic_run"
    if Distributed.get_instance().is_root():
        # restart files with embedded state, at a coupled step boundary
        with Distributed.force_non_distributed(), torch.no_grad():
            run_evaluator_from_config(
                _evaluator_config(
                    ic_run,
                    path,
                    data,
                    n_coupled_steps=1,
                    n_initial_conditions=1,
                    log_to_wandb=False,
                )
            )
    Distributed.get_instance().barrier()

    def run(experiment_dir: pathlib.Path):
        config = {
            "experiment_dir": str(experiment_dir),
            "n_coupled_steps": N_COUPLED_STEPS,
            "checkpoint_path": str(path / "stepper.pt"),
            "logging": {
                "log_to_screen": False,
                "log_to_file": False,
                "log_to_wandb": True,
            },
            "initial_condition": {
                "ocean": {"path": str(ic_run / "ocean" / "restart.nc")},
                "atmosphere": {"path": str(ic_run / "atmosphere" / "restart.nc")},
            },
            "forcing_loader": {
                "atmosphere": {"dataset": dataclasses.asdict(data.atmosphere)},
                "ocean": {"dataset": dataclasses.asdict(data.ocean)},
            },
            "data_writer": dataclasses.asdict(_data_writer_config()),
            "seed": 0,
        }
        config_path = experiment_dir.parent / f"{experiment_dir.name}.yaml"
        if Distributed.get_instance().is_root():
            with open(config_path, "w") as f:
                yaml.dump(config, f)
        Distributed.get_instance().barrier()
        inference_main(str(config_path), segments=2)

    serial_logs, parallel_logs = _run_serial_and_parallel(path, run, monkeypatch)
    if not Distributed.get_instance().is_root():
        return
    assert len(list((path / "serial").glob("segment_*/ocean/restart.nc"))) == 2
    assert_logs_close(serial_logs, parallel_logs, ignore=IGNORED_LOGS)
    assert_netcdf_files_close(path / "serial", path / "parallel")
