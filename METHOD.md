# How Spanloom follows a trace

## From marks to runs

A step connects consecutive marks in one observed span. Spanloom scales the UV map by the flat image width and height, then cuts the step at the boundaries of enabled triangles. Inside a triangle, barycentric coordinates transfer the two ends of the piece to the scan. Each piece keeps its triangle and its interval in the original step. If the line runs along an edge shared by two faces, Spanloom assigns that interval to the face with the lower index.

Spanloom skips intervals where the map has no face or several conflicting faces. To connect two successive pieces it requires continuity in the source span, at least one shared mesh vertex and a discrepancy below 0.000001 voxel between the two positions at the join. This prevents a shortcut through disconnected parts of the chart. The conversion skips all 14,146 interpolated links between spans.

All 101,264 patch-local labels and 115,410 observed spans have at least one piece in the files. The 115,450 runs contain 37,255,694 pieces. Their summed length on the surfaces is 309.859 m, counting overlap. In flat pixels the retained length is 33,941,466.27 out of 33,942,781.21. The denominator includes only the observed strokes. Counts by patch and by scroll are in the [full archive](https://github.com/HyunsikParker/spanloom/releases/download/v1.0.0/Spanloom-1.0.0.zip).

## Geometry

The geometry test uses a fixed set of ten patches per scroll, 360 in all. The split excludes the first 24 rows of the first shard and the 96 patches used in earlier trials. Within a scroll, sort the remaining IDs by the SHA-256 digest of `spanloom-check-v1:` followed by the ID and take the first ten. [The list](benchmarks/panels.json) fixes the exact rows.

An independent check reads the saved curves and solves the affine map from the original vertices without calling the conversion kernel. On 434,412 pieces the largest endpoint discrepancy was 0.000024875 voxel. Of 40,052 complete steps, the check took up to 32 per patch, spaced evenly by index. The resulting 11,509 midpoints all have the same weight.

| Method at the halfway point of a flat step | RMS error in scan-level voxels |
| --- | ---: |
| Copy the scan position of the nearest active vertex in UV | 0.86282118 |
| Average the exact scan positions of the two ends | 0.16953713 |
| Interpolate the stored pieces at the original parameter | 0.00000608 |

The reference maps the midpoint directly through its triangle. The file gave the smallest RMS error on each of the 36 scrolls. The comparison tests the transfer from flat coordinates to the mesh. Measuring detector accuracy would require independent fiber locations. [Per-scroll results](benchmarks/geometry.json)

The [viewer](https://hyunsikparker.github.io/spanloom/) sorts each scroll’s ten patches by the straight-line RMS and shows the fifth. Within that patch the steps appear at ranks `floor(j * (n - 1) / 4)`, with zero-based ranks and `j = 1, 2, 3`, after sorting by midpoint distance. Each plot follows the mapped path and the straight line at 101 matching positions along the flat step. Mesh lines are simplified for display. The distance calculation uses the triangle crossings before display rounding.

## Widths

At each piece midpoint, interpolate the full pixel width between the original marks. Draw a line of that length across the trace at right angles on the flat chart. Sum the lengths of the mapped fragments only when the line crosses the surface without a break. This gives 35,945,749 measured widths and 1,309,945 nulls. The measured pieces cover 96.4643% of the original flat length.

A separate GEOS calculation intersected up to six complete crossbars per patch with the original triangles. For 2,160 probes the mean absolute difference was 11.32264 µm for flat width times voxel pitch and 0.00000453 µm for the stored width. Both measurements refer to the mapped crossbar. The physical diameter remains unknown.

## Training crops

Requiring both endpoints to lie inside a crop drops pieces that cross its boundary. The [box reader](FORMAT.md#scan-boxes) clips each piece to the six planes of the box and retains its source indices.

The check selects three patches per scroll outside the geometry cohort. It ranks runs of at least 250 µm by the SHA-256 digest of `spanloom-box-v1:` followed by the run key, keeping the first run per patch. It takes the first three distinct patches. Each center is the middle stored vertex, rounded to the nearest voxel. The ZYX shapes are 33 × 47 × 65, 65 × 95 × 129 and 97 × 143 × 193.

For all 108 boxes, an independent pass considered every piece in the corresponding scroll. It partitioned candidate segments at the plane crossings and classified the intervals by their midpoints. The NPZ exports matched the keys, piece IDs, triangles, widths and endpoint coordinates of all 35,295 segments. Of those, 491 crossed a boundary. After one indexing pass per scroll the queries read 174 of 1,548 possible row groups. That counts logical groups rather than bytes or elapsed time. [Individual boxes](benchmarks/boxes.json)

## Coverage

To locate gaps in the published [fiber lines and winding predictions](SOURCES.md#comparison-inputs), test a half-millimeter stretch of the stored curve at a time. Count it only if the entire arc stays over 0.5 mm from those lines and crossing points.

| Acquisition and scope | Half-millimeter windows | Clear of the named references | Patches with a clear window |
| --- | ---: | ---: | ---: |
| PHercParis4, probes inside the model’s height range, lines and model | 9,823 | 216 | 32 |
| PHercParis4, all heights, lines and available model points | 18,940 | 8,660 | 476 |
| PHerc0332, hub lines only | 1,508 | 1,012 | 90 |

For comparison with the model, use the first row. Most qualifying windows in the second row have probes outside the model’s height range. The model samples discrete rays. A clear window can still overlap other annotations or a sheet fitted between rays.

**Frames.** The PHercParis4 and PHerc0332 tables refer to level 2 at 9.600 and 9.596 µm per voxel. Divide the level-zero XYZ coordinates of the 645 evaluation files and 266 hub files by four. For the 22,706,484 predicted crossings, use `origin_zyx + step_zyx * t` and reverse the axes. The prediction arrays already use the downsampled frame. For the first row, every probe must satisfy `7500 <= z < 17500` in that frame.

**Distance.** Center nonoverlapping windows along each run. Sample each window at 11 points including the ends, so that any point on the arc lies within 0.025 mm of a probe. Fill the straight segments of the reference lines to a maximum spacing of 0.020 mm, including any connectors across flagged breaks. Every point on a reference line is then within 0.010 mm of a sample. Require all probes to clear 0.535 mm, plus a rounding guard. Subtracting the two allowances leaves 0.500 mm. For the model the same test uses the prediction points as given.

**Export.** Merge adjacent passing windows within one run. Group the resulting arcs by the 1 mm cube that contains their midpoint. Keep the longest arc per cube and break ties by source key. The command below uses all heights. It produced 1,252 collections on PHercParis4 and 226 on PHerc0332. A second check of all 26,490 exported points found none closer than 0.5 mm to the tested samples. The native tools ingested every collection. Inspect each collection before assigning a turn. [Detailed counts](benchmarks/support.json)

## Replay

Extract the full library into the repository root and install the [reader requirements](README.md#start-with-one-patch). The following commands use Python 3.13, a C++17 compiler and fresh output paths.

```sh
python -m pip install -r requirements-replay.txt
python build_kernel.py
python -m pytest -q
python -m benchmarks.boxes Spanloom-1.0.0 boxes.json
python build_examples.py Spanloom-1.0.0 samples
python -m benchmarks.print_figure figure.svg
```

For the original [ATLAS surfaces](SOURCES.md#labels), use the Hugging Face CLI or the exact URLs in [surfaces.json](surfaces.json). The 59 inputs total 15,005,846,627 bytes. Only the surfaces table is needed. The builder checks every shard against its size and hash and can reuse complete shards from its cache.

```sh
hf download Qualzz20/ATLAS-30K --repo-type dataset \
  --revision b1761069bea4b9aa3fe8f788c8417e5dd18b7fed \
  --include 'surfaces/*.parquet' --local-dir atlas
python build_library.py atlas/surfaces rebuilt --cache scratch --jobs 2
python -m benchmarks.roundtrip atlas/surfaces rebuilt detailed.json
python -m benchmarks.plates atlas/surfaces rebuilt detailed.json new_plates
python pack_release.py rebuilt new_archives
```

For a single-shard trial, use `python -m spanloom build atlas/surfaces/train-00000-of-00059.parquet one.parquet`. A shard can contain more than one scan. Select a patch before exporting points. For a fresh build, compare the catalog totals and the geometry checks. Compiler and compression versions can affect file hashes.

To test the native tools, build the two [upstream commands](SOURCES.md#software). Pass their bin directory to the check. It writes temporary stores. The [recorded test](benchmarks/vc-object.json) used one run per scroll with 612 points in total. All coordinates survived the round trip. A separate check of the viewer downloads recovered 121 collections with 2,430 points.

```sh
python check_villa.py Spanloom-1.0.0 /path/to/build/bin
```

The coverage calculation is optional. Read the [data server terms](https://dl.ash2txt.org/LICENSE.txt) before downloading the comparison inputs. Keep them and the candidate files private. The download checks 911 line files and 35 arrays against [the manifest](benchmarks/references.json), about 572 MB in total. Rerunning the command verifies and reuses complete files.

```sh
python -m benchmarks.fetch_references refs
python -m benchmarks.coverage Spanloom-1.0.0 refs/lines refs/winding_inference comparison --write-points
```

Omit `--write-points` to produce counts alone. The downloader stops on a file-count or checksum mismatch.
