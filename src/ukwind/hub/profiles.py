"""Vertical wind-profile laws for extrapolating wind speed in height. Pure, vectorised numpy.

Every function works elementwise on arrays (or xarray objects) of matching shape. Heights
are in metres above ground and speeds in m/s. ECMWF surface fluxes are positive
*downward*, so an upward (daytime, unstable) sensible heat flux is a negative `ishf`.

References
- Power law and shear exponent: e.g. Gualtieri (2021), Energies 14, 4169,
  doi:10.3390/en14144169.
- Diabatic (MOST) profile: Businger et al. (1971), doi:10.1175/1520-0469(1971)028<0181:FPRITA>2.0.CO;2;
  Dyer (1974), doi:10.1007/BF00240838; Paulson (1970) for the integrated unstable form,
  doi:10.1175/1520-0450(1970)009<0857:TMROWS>2.0.CO;2; Beljaars and Holtslag (1991) for the
  stable form, doi:10.1175/1520-0450(1991)030<0327:FPOLSF>2.0.CO;2.
- Sea roughness: Charnock (1955), doi:10.1002/qj.49708135027.
- Boundary-layer-aware profile: Gryning et al. (2007), Boundary-Layer Meteorol. 124, 251-268,
  doi:10.1007/s10546-007-9166-9 (closed access). The equations and constants here are taken
  from open sources by the same group: Gryning, Batchvarova and Brümmer, HARMO-11 (2007),
  eqs. 7, 12, 15-19, https://www.harmo.org/Conferences/Proceedings/_Cambridge/publishedSections/Op295-299.pdf,
  and Peña (2009), Risø-PhD-45(EN), Appendix G and p. 34,
  https://backend.orbit.dtu.dk/ws/files/3737370/ris-phd-45.pdf.
"""

from __future__ import annotations

import numpy as np


KAPPA = 0.4
G = 9.80665
R_DRY = 287.06
R_VAP = 461.52
CP_DRY = 1004.7
NU_AIR = 1.5e-5  # kinematic viscosity of air, m2/s
OMEGA = 7.292e-5  # Earth's rotation, rad/s
MIN_SPEED = 0.1  # m/s; floor for ratios and logs of speed

GRYNING_B_STABLE = 4.7  # phi_m = 1 + b z/L (Peña 2009, p. 34)
GRYNING_A_UNSTABLE = 12.0  # phi_m = (1 - a z/L)^(-1/3), after Carl et al. (1973) (HARMO-11 eq. 13)
# Neutral u*/(f L_MBL) = A ln(u*/(f z0)) + B (HARMO-11 eq. 18)
GRYNING_MBL_A, GRYNING_MBL_B = -2.0, 55.0
GRYNING_MBL_STABILITY = 400.0  # stability factor exp(-(u*/(f L))^2 / 400) (HARMO-11 eq. 19)


# --- Power and log laws ---------------------------------------------------------------

def power_law(u_ref, z_ref, z, alpha):
    """U(z) = U(z_ref) (z / z_ref)^alpha."""
    return u_ref * (z / z_ref) ** alpha


def shear_exponent(u1, z1, u2, z2):
    """The power-law exponent alpha through (z1, u1) and (z2, u2)."""
    return np.log(np.maximum(u2, MIN_SPEED) / np.maximum(u1, MIN_SPEED)) / np.log(z2 / z1)


def log_linear(u1, z1, u2, z2, z):
    """Wind linear in ln z through two heights: the neutral log law with z0 fitted to both.

    Fitting U = (u*/kappa) ln(z/z0) through two heights and evaluating at z gives exactly
    this, whatever z0 comes out (it is an effective roughness that absorbs stability).
    """
    return u2 + (u2 - u1) * np.log(z / z2) / np.log(z2 / z1)


def log_law_ratio(u_ref, z_ref, z, z0):
    """Neutral log law anchored at a reference wind: U(z) = U_ref ln(z/z0) / ln(z_ref/z0)."""
    return u_ref * np.log(z / z0) / np.log(z_ref / z0)


def z0_charnock(ustar, charnock):
    """Sea-surface roughness: Charnock plus the smooth-flow term, z0 = a u*^2/g + 0.11 nu/u*."""
    ustar = np.maximum(ustar, 1e-3)
    return charnock * ustar**2 / G + 0.11 * NU_AIR / ustar


# --- Stability --------------------------------------------------------------------------

def specific_humidity(dewpoint, pressure):
    """Specific humidity (kg/kg) from dew point (K) and pressure (Pa), saturated over water."""
    e = 611.21 * np.exp(17.502 * (dewpoint - 273.16) / (dewpoint - 32.19))
    eps = R_DRY / R_VAP
    return eps * e / (pressure - (1 - eps) * e)


def obukhov_length(ustar, ishf, ie, t2m, d2m, sp):
    """Obukhov length L (m) from ERA5 instantaneous surface fluxes.

    L = -u*^3 Tv / (kappa g <w'Tv'>), with the buoyancy flux <w'Tv'> = <w'T'> + 0.61 T <w'q'>.
    `ishf` (W/m2) and `ie` (kg m-2 s-1) are ECMWF instantaneous sensible heat and moisture
    fluxes, positive downward. L < 0 is unstable, L > 0 stable, |L| -> inf neutral.
    """
    q = specific_humidity(d2m, sp)
    tv = t2m * (1 + 0.609133 * q)
    rho = sp / (R_DRY * tv)
    w_t = -ishf / (rho * CP_DRY)  # upward kinematic heat flux, K m/s
    w_q = -ie / rho  # upward kinematic moisture flux
    w_tv = w_t + 0.609133 * t2m * w_q
    with np.errstate(divide="ignore", invalid="ignore"):
        return -np.maximum(ustar, 1e-3) ** 3 * tv / (KAPPA * G * w_tv)


def stability_class(obukhov):
    """Five classes of L (m): very unstable (-100, 0), unstable [-500, -100], neutral |L| > 500,
    stable [100, 500], very stable (0, 100)."""
    L = np.asarray(obukhov)
    out = np.full(L.shape, "neutral", dtype=object)
    out[(L < 0) & (L > -100)] = "very unstable"
    out[(L <= -100) & (L >= -500)] = "unstable"
    out[(L >= 100) & (L <= 500)] = "stable"
    out[(L > 0) & (L < 100)] = "very stable"
    return out


STABILITY_ORDER = ["very unstable", "unstable", "neutral", "stable", "very stable"]


def psi_m_unstable(zeta):
    """Integrated stability function for momentum, unstable side (Businger-Dyer, Paulson 1970)."""
    x = (1 - 16 * np.minimum(zeta, 0.0)) ** 0.25
    return 2 * np.log((1 + x) / 2) + np.log((1 + x**2) / 2) - 2 * np.arctan(x) + np.pi / 2


def psi_m_stable_linear(zeta):
    """Stable side, linear form psi = -5 zeta (Businger et al. 1971; Dyer 1974)."""
    return -5.0 * np.maximum(zeta, 0.0)


def psi_m_stable_bh91(zeta, a=1.0, b=2 / 3, c=5.0, d=0.35):
    """Stable side, Beljaars and Holtslag (1991): stays bounded in strongly stable conditions."""
    zeta = np.maximum(zeta, 0.0)
    return -(a * zeta + b * (zeta - c / d) * np.exp(-d * zeta) + b * c / d)


def psi_m(zeta, stable="bh91"):
    """psi_m(zeta) with the unstable form for zeta < 0 and the chosen stable form for zeta >= 0."""
    stable_form = {"bh91": psi_m_stable_bh91, "linear": psi_m_stable_linear}[stable]
    zeta = np.asarray(zeta, dtype=np.float64)
    return np.where(zeta < 0, psi_m_unstable(zeta), stable_form(zeta))


def most_ratio(u_ref, z_ref, z, z0, obukhov, stable="bh91"):
    """Diabatic (MOST) profile anchored at a reference wind.

    U(z) = U_ref [ln(z/z0) - psi(z/L) + psi(z0/L)] / [ln(z_ref/z0) - psi(z_ref/L) + psi(z0/L)].
    NaN where the denominator is not positive.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        inv_l = np.where(np.isfinite(obukhov), 1.0 / obukhov, 0.0)

        def shape(height):
            return np.log(height / z0) - psi_m(height * inv_l, stable) + psi_m(z0 * inv_l, stable)

        top, bottom = shape(z), shape(z_ref)
        return np.where(bottom > 0.1, u_ref * top / bottom, np.nan)


# --- Gryning et al. (2007) ----------------------------------------------------------------

def coriolis(latitude):
    return 2 * OMEGA * np.sin(np.radians(latitude))


def inverse_l_mbl(ustar, f, z0, obukhov):
    """1 / L_MBL, the middle-boundary-layer length scale, from Rossby-number similarity.

    u*/(f L_MBL) = (-2 ln(u*/(f z0)) + 55) exp(-(u*/(f L))^2 / 400)  (HARMO-11 eqs. 18-19).
    The stability factor makes L_MBL longer away from neutral, without bound in strongly
    stable or unstable conditions, so the inverse is returned (0 means no MBL term).
    """
    ustar = np.maximum(ustar, 1e-3)
    with np.errstate(divide="ignore", invalid="ignore"):
        inv_l = np.where(np.isfinite(obukhov), 1.0 / obukhov, 0.0)
    neutral = np.maximum(GRYNING_MBL_A * np.log(ustar / (f * z0)) + GRYNING_MBL_B, 0.0)
    return f / ustar * neutral * np.exp(-((ustar * inv_l / f) ** 2) / GRYNING_MBL_STABILITY)


def psi_m_gryning_unstable(zeta):
    """psi_m for phi_m = (1 - 12 zeta)^(-1/3), the unstable form of Gryning (HARMO-11 eq. 16)."""
    x = (1 - GRYNING_A_UNSTABLE * np.minimum(zeta, 0.0)) ** (1 / 3)
    return (1.5 * np.log((1 + x + x**2) / 3) - np.sqrt(3) * np.arctan((1 + 2 * x) / np.sqrt(3))
            + np.pi / np.sqrt(3))


def gryning_shape(z, z0, obukhov, zi, inv_lmbl):
    """kappa U(z) / u*_0 of Gryning et al. (2007), with z capped at zi (u* is zero above it).

    Neutral:  ln(z/z0) + z/L_MBL - (z/zi)(z / 2L_MBL)       (HARMO-11 eq. 7)
    Stable:   adds + b (z/L)(1 - z / 2zi), b = 4.7           (eq. 12)
    Unstable: adds - psi_m(z/L), phi_m = (1 - 12 z/L)^(-1/3) (eq. 17)
    """
    z = np.minimum(z, zi)
    with np.errstate(divide="ignore", invalid="ignore"):
        inv_l = np.where(np.isfinite(obukhov), 1.0 / obukhov, 0.0)
    base = np.log(z / z0) + z * inv_lmbl - (z / zi) * z * inv_lmbl / 2
    stable = GRYNING_B_STABLE * z * inv_l * (1 - z / (2 * zi))
    unstable = -psi_m_gryning_unstable(z * inv_l)
    return base + np.where(inv_l > 0, stable, unstable)


def gryning_ratio(u_ref, z_ref, z, z0, obukhov, zi, ustar, latitude):
    """Gryning et al. (2007) profile anchored at a reference wind (u*_0 cancels in the ratio)."""
    zi = np.maximum(zi, 2 * z0 + 1.0)
    inv_lmbl = inverse_l_mbl(ustar, coriolis(latitude), z0, obukhov)
    top, bottom = (gryning_shape(h, z0, obukhov, zi, inv_lmbl) for h in (z, z_ref))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(bottom > 0.1, u_ref * top / bottom, np.nan)
