# Reading Spanloom files

## Files and coordinates

Extract each archive separately. They all share the top-level folder `Spanloom-1.0.0`. A scroll ZIP contains one Parquet file. The full ZIP adds `catalog.json` with hashes and totals, and `patches.jsonl.gz` with a line for each source patch, including its shard and zero-based row. The small [viewer samples](docs/points) contain point collections instead of Parquet.

The coordinate frame is the tuple `(scroll, scan, level, pitch_um)`. The `scan` URL includes the level. `pitch_um` is the voxel pitch at that level. Applying the factor again would change the scale. You can read the labels without opening the URL.

Positions use **X, Y, Z** order in the Parquet table and the point collections. The box exporter uses **Z, Y, X** for indexing arrays. At a different resolution, match the physical origin and axis directions as well as the pitch.

## Parquet rows

Each row follows an observed span until the next break or the end of the span. All indices start at zero. The file metadata identifies the format (`spanloom = 1`) and the revision of the labels.

| Column | Meaning |
| --- | --- |
| `key` | `patch/fiber_index/span/run`. Stable within this release. |
| `patch`, `scroll` | ATLAS patch ID and specimen. |
| `scan`, `level`, `pitch_um` | Array, pyramid level and micrometers per voxel. |
| `fiber_index`, `fiber_id` | Position in the patch's fiber list and the ID stored at that position. Neither identifies a physical fiber across patches. |
| `span`, `run` | Position in the observed spans and the ordinal of the connected part within that span. |
| `score`, `span_score` | Source scores for the fiber and span. Their calibration as probabilities is unknown. |
| `length_um` | Sum of the piece lengths before rounding the local offsets. |
| `origin_xyz`, `offset_xyz` | An integer reference point for this patch and a list of float32 displacement vectors from it. |
| `source_t` | For every vertex, a position in the original span. For example, 4.25 means one quarter of the way from point 4 to point 5 on the flat map. |
| `face` | Source triangle for each piece. Twice the row-major cell number plus 0 for the first triangle or 1 for the second. |
| `width_px` | Estimated full width in flat pixels at each piece midpoint. |
| `width_um` | Length on the surface of a transverse line of that width, or null if Spanloom could not follow it all the way. |

Use `coords(run)` from `spanloom.library`, or convert both the origin and offsets to float64 before adding. A sum in float32 can lose a small bend far from the origin. `source_t` and `offset_xyz` have the same length. The lists of faces and widths each have one fewer entry: piece `i` goes from vertex `i` to vertex `i+1`.

Null means unknown. For a complete width, Spanloom follows a line perpendicular to the trace on the flat map. A fold can change the angle on the physical sheet. See [how widths are measured](METHOD.md#widths).

## Scan boxes

Read many crops from the same Parquet file in one session:

```python
from spanloom.window import WindowReader

with WindowReader("Spanloom-1.0.0/PHerc0332.parquet") as reader:
    first = reader.read([4478, 1405, 1344], [33, 47, 65])
    second = reader.read([4478, 1405, 1344], [33, 47, 32])
    print(first["segments_zyx"].shape, second["segments_zyx"].shape)
```

The reader scans the coordinate columns once to build a bounding box for each run. Later queries open only row groups whose bounds might intersect the requested box. The reader clips each straight piece to the closed interval between the first and last voxel centers. A dimension of one gives a plane. A piece resting in the plane can survive, but a single point of contact contributes no line.

The command in the [quick start](README.md#take-a-training-crop) saves the same arrays to NPZ. Read them with `allow_pickle=False`.

- `segments_zyx` has shape `(n, 2, 3)`. Add `start_zyx` to either endpoint to recover a global ZYX coordinate. Inside the box each coordinate lies between zero and `shape_zyx - 1`.
- For segment `j`, `keys[run[j]]` identifies the source run and `piece[j]` locates the piece in that run. `source_t[j]` holds the two parameters after clipping. Segment order follows the file.
- `face`, `width_px` and `width_um` refer to the original piece. A clipped segment inherits its width. Missing physical widths become NaN.
- `scroll`, `scan`, `level` and `pitch_um` carry the frame. An empty crop retains these fields and returns a segment array of shape `(0, 2, 3)`.

Keep unlabeled voxels out of the loss unless you have independent negatives. Nearby curves can represent the same sheet. The boxes describe labels only. Check the allowed spatial bounds before adding CT context for a competition.

## Binding a volume

The viewer ZIPs and default `pcl` output have no volume binding or absolute winding labels. Use one document per scan frame. Before fitting, compare the array URL and acquisition with the target volume. Read its exact ID from `metadata.json`.

Pass that ID to `--volume-id` and the number of stored units per catalog voxel to `--scale-factor`. These options add coordinate metadata. They leave the points in their original units. If you have verified that the origins coincide and one stored voxel spans four catalog voxels on every axis, use 0.25. For equal units it is 1. An axis permutation or an origin shift requires a separate transform. See the [upstream definition](SOURCES.md#software).

The exporter samples at equal distances along each run, including its endpoints. Collection UUIDs depend on the source key, release, frame, binding and sampled positions. Point numbers are local to the document. Changing the sampling interval can change a UUID. Use the original run key to find the full curve.

Split the training and validation sets before cutting boxes. To test on an unseen scroll, keep all its patches together.
