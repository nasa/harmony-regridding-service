# Change Log

The Harmony Regridding Service follows semantic versioning. All notable changes
to this project will be documented in this file. The format is based on [Keep a
Changelog](http://keepachangelog.com/en/1.0.0/).

## [v1.11.2] - 2026-12-04

### Changed

- Raises a `SourceGridTooSmall` exception for requests that regrid a source grid with fewer
  than three columns or two rows. The error message asks for a larger spatial subset.

- In some cases, explicit errors are now raised instead of being transformed into generic
  SourceDataError("cannot compute projected source grids").

## [v1.11.1] - 2026-11-02

### Changed

- Changes image to `python:3.13-slim`
  - rebuild mitigates (CVE-2026-111497)

## [Unreleased]

### Fixed

- Derive resampled coordinate bounds from the target pixel sizes so one-row and
  one-column output grids can be written without indexing a nonexistent cell.

## [v1.11.0] - 2026-09-29

### Added

- Adds or updates `history` and `history_json` global attributes of the output
  file recording the version of the service, the time of the regridding operation
  and the regridding parameters from the Harmony message.

## [v1.10.2] - 2026-05-14

### Changed

- Updated `get_excluded_variables()` to utilize the
  `get_excluded_science_variables()` method from `earthdata-varinfo`
  for consistency and commonality.

## [v1.10.1] - 2026-01-06

### Changed

- Python service lib updated to 3.13.

## [v1.10.0] - 2025-11-13

### Changed

- Add configuration for SPL3SMP, SPL3SMP_E, SPL3SMA, and SPL3FTA to support root-level dimensions.

## [v1.9.1] - 2025-10-14

### Changed

- Changed internal handling of logging to ensure all logs are included with appropriate metadata when running as a harmony service.


## [v1.9.0] - 2025-10-08

### Added

- Configuration fix the metadata in `TEMPO_CLDO4_L3` files, allowing them to be regridded.

## [v1.8.0] - 2025-09-26

### Changed

- Changes how implicit grids are determined. To determine the limits of an implicit grid in geographic space, each cell center and all four corners are transformed from the projected space into longitude, latitude and those values are used to determine the limits of the output grid, preventing an accidental cut off of the grid cell edges. Previously, only cell centers were used.

## [v1.7.1] - 2025-09-22

### Changed

- No user facing changes.
  - Updates GitHub workflow actions to allow correct release note extraction.

## [v1.7.0] - 2025-09-17

### Changed

- Python dependency updates.
- Changes service exceptions to throw Harmony No Retry errors for cases that will not be resolved by a retry.

## [v1.6.0] - 2025-09-12

### Changed

- Unprocessable variables are excluded from output. These include any string
  variable or any variable configured for exclusion via earthata-varinfo's
  ExcludedScienceVariables.
- When an unprocessable variable was explicitly requested by the user, the
  request will fail with an error.

## [v1.5.0] - 2025-08-11

### Changed

- Source files that have grid_mapping values pointing to variables will have
  those variables removed in the output file as they are no longer valid.


## [v1.4.0] - 2025-06-09

### Changed

- Implicit grids are now determined by their source grid information.

    + This includes multiple target areas for collections that have multiple
    horizontal grids (polar and global for example).  The target grid areas are
    determined by the min/max values of the source data's longitude and
    latitude values of their cell centers.  The geographic resolution, width or
    height of a gridcell in degrees is estimated by converting the projected
    cell width or height from meters to degrees using the circumference of the
    Earth using the WGS84 equatorial radius of 6,378,137 meters. This
    resolution will be adjusted so that there are an integer number of columns
    and rows in the target grid.

## [v1.3.0] - 2025-06-04

### Changed

- Adds functionality that allows the regridder to implicitly determine grid
parameters when the user does not provide the scale extent or resolution,
based on the source grid parameters.

## [v1.2.0] - 2025-05-21

### Added

- Adds support for resampling variables with without the horizontal grid
  dimensions varying fastest.  Specifically SMAP L3 `landcover_class` and
  `landcover_class_fraction` have dimension order `('/y', '/x', '/lc_type')`,
  we reorder the dimesions to put the horizontal dims last to resample
  properly. We leave this order in the output file.

- Adds support for output file compression.

## [v1.1.1] - 2025-05-13

### Changed

- Internal changes.
  + Refactors `regridding_service.py` by separating functions into new
  modules.


## [v1.1.0] - 2025-05-05

### Added
- Adds Command line entrypoint for testing the service without Docker.
- Adds support and configuraton for input files that have projected
  coordinates. These include the SMAP L4 Collections SPL4CMDL, SPL4SMAU,
  SPL4SMGP and SPL4SMLM.

### Fixed
- Fixes handling of certain fill values.

### Changed
- Internal changes.
  + Python service lib updated to 3.12.
  + Python lib dependencies are updated.
  + Refactors applied.
  + `test_regridding_service.py` converted to pytest.
  + Adds python fixture for SPL4SMAU-like test file.


## [v1.0.6] - 2025-03-24

### Changed
- This version should show no user facing changes. Python libraries are updated
  and inconsequential internal refactorings have been made.


## [v1.0.5] - 2025-03-20

### Changed
- This version should show no user facing changes. The pre-commit and
  linting is updated to a more modern mechanism.

## [v1.0.4] - 2024-09-30

### Changed
This version of the Harmony Regridding Service updates most dependency versions,
most notably updating to `harmony-service-lib-py==2.0.0`. This is a breaking
change in the package, requiring the renaming of imports in the Harmony
Regridding Service.

## [v1.0.3] - 2024-09-26

### Changed
This version of the Harmony Regridding Service updates the version of the
`harmony-service-lib` used to 1.1.0. There are no functional updates in this
version of the Harmony Regridding Service.

## [v1.0.2] - 2024-09-23

### Changed
This version of the Harmony Regridding Service updates to use
`earthdata-varinfo==3.0.0`, which primarily requires updates to the
configuration file the Harmony Regridding Service uses to specify metadata
overrides and excluded science variables to `earthdata-varinfo`.

This update also ensures that the Docker images used for local testing are
named `ghcr.io/nasa/harmony-regridding-service` and
`ghcr.io/nasa/harmony-regridding-service-test`, to comply with the released
image name for the service, and the name that Harmony-in-a-Box is looking for.

## [v1.0.1] - 2024-06-20

### Changed
This version of the Harmony Regridding Service updates to use Python 3.11.

## [v1.0.0] -  2024-04-12

This version of the Harmony Regridding Service contains all functionality
previously released internally to EOSDIS as `sds/harmony-regridder:0.0.4`.
Minor reformatting of the repository structure has occurred to comply with
recommended best practices for a Harmony backend service repository, but the
service itself is functionally unchanged. Additional contents to the repository
include updated documentation and files outlined by the
[NASA open-source guidelines](https://code.nasa.gov/#/guide).

For more information on internal releases prior to NASA open-source approval,
see legacy-CHANGELOG.md.

[v1.11.2]: https://github.com/nasa/harmony-regridding-service/releases/tag/1.11.2
[v1.11.1]: https://github.com/nasa/harmony-regridding-service/releases/tag/1.11.1
[v1.11.0]: https://github.com/nasa/harmony-regridding-service/releases/tag/1.11.0
[v1.10.2]: https://github.com/nasa/harmony-regridding-service/releases/tag/1.10.2
[v1.10.1]: https://github.com/nasa/harmony-regridding-service/releases/tag/1.10.1
[v1.10.0]: https://github.com/nasa/harmony-regridding-service/releases/tag/1.10.0
[v1.9.1]: https://github.com/nasa/harmony-regridding-service/releases/tag/1.9.1
[v1.9.0]: https://github.com/nasa/harmony-regridding-service/releases/tag/1.9.0
[v1.8.0]: https://github.com/nasa/harmony-regridding-service/releases/tag/1.8.0
[v1.7.1]: https://github.com/nasa/harmony-regridding-service/releases/tag/1.7.1
[v1.7.0]: https://github.com/nasa/harmony-regridding-service/releases/tag/1.7.0
[v1.6.0]: https://github.com/nasa/harmony-regridding-service/releases/tag/1.6.0
[v1.5.0]: https://github.com/nasa/harmony-regridding-service/releases/tag/1.5.0
[v1.4.0]: https://github.com/nasa/harmony-regridding-service/releases/tag/1.4.0
[v1.3.0]: https://github.com/nasa/harmony-regridding-service/releases/tag/1.3.0
[v1.2.0]: https://github.com/nasa/harmony-regridding-service/releases/tag/1.2.0
[v1.1.1]: https://github.com/nasa/harmony-regridding-service/releases/tag/1.1.1
[v1.1.0]: https://github.com/nasa/harmony-regridding-service/releases/tag/1.1.0
[v1.0.6]: https://github.com/nasa/harmony-regridding-service/releases/tag/1.0.6
[v1.0.5]: https://github.com/nasa/harmony-regridding-service/releases/tag/1.0.5
[v1.0.4]: https://github.com/nasa/harmony-regridding-service/releases/tag/1.0.4
[v1.0.3]: https://github.com/nasa/harmony-regridding-service/releases/tag/1.0.3
[v1.0.2]: https://github.com/nasa/harmony-regridding-service/releases/tag/1.0.2
[v1.0.1]: https://github.com/nasa/harmony-regridding-service/releases/tag/1.0.1
[v1.0.0]: https://github.com/nasa/harmony-regridding-service/releases/tag/1.0.0
