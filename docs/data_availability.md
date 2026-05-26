# Data Availability Notes

The river network and hydro-environmental attribute data used in this study are available from the HydroSHEDS project. Specifically, the workflow uses BasinATLAS and RiverATLAS datasets (version 1.0) provided by HydroATLAS:

https://www.hydrosheds.org/page/hydroatlas

Dynamic hydroclimatic forcing and target variables are derived from publicly available reanalysis products, including ERA5-Land, ERA5 atmospheric pressure-level fields, and MERRA-2 aerosol optical-depth products. Users should obtain these datasets from their official providers and then run the preprocessing scripts supplied with this repository.

In-situ station observations used for localized event checks are subject to the access conditions of the original providers and are not redistributed by this repository.

Large processed tensors, model weights, generated logs, and figure outputs are not tracked in git. If required for peer review, they should be deposited separately in an external archive or supplied through a journal-approved data repository.
