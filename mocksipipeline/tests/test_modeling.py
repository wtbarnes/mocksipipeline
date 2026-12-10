"""
Test modeling of counts at the detector plane
"""
import astropy.units as u
import ndcube
import numpy as np
import pytest
from astropy.coordinates import SkyCoord
from ndcube.extra_coords import QuantityTableCoordinate
from sunpy.coordinates import Helioprojective, get_earth

from mocksipipeline.instrument.configuration import moxsi_short
from mocksipipeline.modeling import (compute_flux_point_source,
                                     convolve_with_response)

DISPERSED_CHANNELS = {c.spectral_order: c for c in moxsi_short if 'filtergram' not in c.name}


@pytest.mark.parametrize('order', [1, -1, 3, -3])
def test_point_source_flux_is_per_pixel(order):
    channel = DISPERSED_CHANNELS[order]
    wavelength = np.arange(0.5, 90, 0.01) * u.AA
    intensity = ndcube.NDCube(
        np.ones(wavelength.shape),
        wcs=QuantityTableCoordinate(wavelength, names='wavelength', physical_types='em.wl').wcs,
        unit='ph / (s cm2 AA sr)',
    )
    observer = get_earth('2020-01-01')
    location = SkyCoord(Tx=0*u.arcsec, Ty=0*u.arcsec, frame=Helioprojective(observer=observer))

    total = compute_flux_point_source(intensity, location, [channel])['total']

    # Adding up the flux in every pixel should give all of the flux in that order
    pixel, _, _ = channel.get_wcs(observer).world_to_pixel(location, channel.wavelength)
    idx = np.argsort(pixel)
    whole_pixels = np.arange(np.ceil(pixel.min()), np.floor(pixel.max()) + 1)
    flux_per_pixel = np.interp(whole_pixels, pixel[idx], total.data[idx])
    expected = convolve_with_response(intensity, channel).data.sum()
    assert np.isclose(flux_per_pixel.sum(), expected, rtol=0.01, atol=0)
