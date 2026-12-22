# Geoid height EGM96

`egm96_15.npz`: height of the geoid (mean sea level) above the WGS 84 ellipsoid,
worldwide every 0.25°, 90° N to 90° S (721 rows), 180° W to 179.75° E (1440 columns).

* Model: EGM96, National Geospatial-Intelligence Agency (NGA), public domain
* Source: `us_nga_egm96_15.tif` of the PROJ data collection, https://cdn.proj.org
  (SHA-256 db493027562c9b004d7220fa881f5603adada4e1c5029b933fa7de4547b0e78d)
* Changed: rounded to centimetres and stored as differences between neighbours
  (`delta_cm`, 16 bit); `geoid.py` restores the grid. At most 5 mm off the source.
