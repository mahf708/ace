"""Features that are wrong with spatial parallelism must refuse to run with it."""

import datetime
import unittest.mock

import pytest
import torch

from fme.ace.stepper.forcing_jitter import ForcingJitterConfig, validate_forcing_jitter
from fme.core.coordinates import HybridSigmaPressureCoordinate
from fme.core.corrector.atmosphere import (
    AtmosphereCorrectorConfig,
    CO2HeatingConfig,
    EnergyBudgetConfig,
)
from fme.core.distributed import Distributed
from fme.core.distributed.distributed import SpatialParallelismNotImplemented
from fme.core.gridded_ops import LatLonOperations
from fme.coupled.data_loading import getters


@pytest.fixture
def spatial_parallelism():
    with unittest.mock.patch.object(
        Distributed,
        "has_spatial_parallelism",
        new_callable=unittest.mock.PropertyMock,
        return_value=True,
    ):
        yield


def test_forcing_jitter(spatial_parallelism):
    validate_forcing_jitter([], {"co2"})  # unused: no error
    with pytest.raises(SpatialParallelismNotImplemented, match="forcing_jitter"):
        validate_forcing_jitter([ForcingJitterConfig(name="co2", sigma=0.1)], {"co2"})


@pytest.fixture
def data_parallelism():
    with (
        unittest.mock.patch.object(
            Distributed,
            "total_data_parallel_ranks",
            new_callable=unittest.mock.PropertyMock,
            return_value=2,
        ),
        unittest.mock.patch.object(
            Distributed,
            "world_size",
            new_callable=unittest.mock.PropertyMock,
            return_value=4,
        ),
    ):
        yield


def test_coupled_inference_data(spatial_parallelism, data_parallelism):
    # coupled inference supports spatial parallelism, but not together with
    # data parallelism: the ocean runs replicated on the spatial co-ranks
    with pytest.raises(SpatialParallelismNotImplemented, match="Coupled inference"):
        getters.get_inference_data(*[unittest.mock.MagicMock()] * 4)


def test_spatially_replicated(spatial_parallelism, data_parallelism):
    with pytest.raises(SpatialParallelismNotImplemented, match="data parallelism"):
        with Distributed.get_instance().spatially_replicated():
            pass


def test_coupled_training_data(spatial_parallelism):
    with pytest.raises(SpatialParallelismNotImplemented, match="Coupled data loading"):
        getters._build_gridded_data(*[unittest.mock.MagicMock()] * 3, train=True)


def test_learned_corrections(spatial_parallelism):
    def build(learned: bool):
        config = AtmosphereCorrectorConfig(
            total_energy_budget_correction=EnergyBudgetConfig(
                method="constant_temperature",
                co2_heating=CO2HeatingConfig(
                    reference_co2=3e-4, learn_forcing_per_ln_co2=learned
                ),
            )
        )
        return config._build(
            gridded_operations=LatLonOperations(torch.ones(4, 8)),
            vertical_coordinate=HybridSigmaPressureCoordinate(
                torch.arange(3.0), torch.arange(3.0)
            ),
            timestep=datetime.timedelta(hours=6),
        )

    build(learned=False)
    with pytest.raises(SpatialParallelismNotImplemented, match="co2_heating"):
        build(learned=True)
