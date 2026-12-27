# USGS Maps

One C executable aligns declassified satellite photographs with Esri World Imagery over Ukraine and serves a Leaflet map. If Esri has no usable image for a tile, the aligner requests the same tile from [EOX Sentinel-2 Cloudless](https://maps.eox.at/). If Sentinel has none either, the aligner uses the corresponding quadrant of the Esri image one zoom level up. Missing coverage still stops the scan, and so does a server that fails to answer for five minutes. The EOX mosaic contains modified Copernicus Sentinel data from 2025 and is available under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).

The aligner reads local Copernicus GLO-30 elevation tiles first. For missing land tiles it requests the same raster from the [Copernicus elevation archive](https://copernicus-dem-30m.s3.amazonaws.com/readme.html). Only a confirmed ocean tile can use sea level. Missing land elevations still stop the alignment.

On startup the map is empty. The app aligns one available scan at a time, smallest first, using all available CPU threads for parallel work within the scan. Downloads continue independently. A footprint in the catalogue is only a first guess: a strip that is not found there is searched for up to 80 km around it. Each photograph appears after it passes verification. Verification covers every part of the photograph that shows ground, and any failed check rejects it. Solid cloud, open water and blank film have nothing to compare. These areas are skipped and counted in the log. Where `data/lines.db` holds no roads, the image alone decides. Alignment results live only in memory.

The app caches reference map tiles on disk in `data/tiles.sqlite`, and later runs use the cached tiles. Failed and missing tiles are not cached. Delete the file while the app is stopped to fetch current imagery.

## Run

Mount the archive root at `/data` and open [localhost:26603](http://localhost:26603).

```sh
docker run --rm -p 26603:26603 \
  --mount type=bind,src="$ARCHIVE",dst=/data \
  ghcr.io/caunt/usgs-maps:latest \
  --username "$USGS_USERNAME" --token "$USGS_TOKEN"
```

The credentials are USGS M2M credentials. Omit both arguments if all scans are on disk. The app clears its argument strings after startup. Docker administrators can still read the container configuration.

The image expects an existing archive. The following paths are relative to its root.

| Path | Contents |
| --- | --- |
| `data/films.sqlite` | USGS catalog, product IDs, footprints and download status |
| `data/places.sqlite` | Ukrainian settlements and boundaries in Web Mercator |
| `data/lines.db` | Road geometry and spatial index |
| `data/elevation/` | Copernicus DEM tiles |
| `data/tiles.sqlite` | Disk cache of the original reference map tiles |
| `scans/`, `store/` | Downloads and losslessly tiled TIFF sheets |
| `scratch/`, `run/` | Incomplete transfers and the process lock |

## Build and test

```sh
docker build -t usgs-maps .
```

The build runs `make check` before producing the image. The tests use Criterion, AddressSanitizer and UndefinedBehaviorSanitizer. `make format` applies Uncrustify’s blank-line rules and clang-format’s layout rules. `make lint` verifies the result and runs clang-tidy. The build stage contains the full toolchain.

The executable embeds the page and [Leaflet](src/web/leaflet/LICENSE). The correlation kernel uses AVX2 and FMA on x86-64 and NEON on ARM64. The published image targets x86-64-v3.
