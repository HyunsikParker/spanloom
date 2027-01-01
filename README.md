# Spanloom

[ATLAS-30K](https://huggingface.co/datasets/Qualzz20/ATLAS-30K) marks large papyrus fibers on flat maps. Back in the scan, a fiber can bend between two marks. Spanloom follows the line across the triangles of the sheet and records each bend in scan coordinates. At a break in the trace, it stops.

[Open the trace viewer](https://hyunsikparker.github.io/spanloom/) · [Download one scroll](https://hyunsikparker.github.io/spanloom/#library) · [All 36 scrolls, 978 MB](https://github.com/HyunsikParker/spanloom/releases/download/v1.0.0/Spanloom-1.0.0.zip) · [Checksums](SHA256SUMS)

![Three patches of papyrus with a step circled on each. At the midpoint the straight line misses the surface position by 0.605, 0.772 and 1.753 micrometers.](docs/comparison.svg)

On PHerc0332, the ends of the circled step are 87.54 µm apart. The step crosses ten triangles. [Move the marker](https://hyunsikparker.github.io/spanloom/?scroll=PHerc0332) to see where the straight line cuts the corner. The grid follows the sheet.

## Start with one patch

[Download the three runs in the right panel](docs/points/PHerc0332.zip) as 64 VC3D points. For the curves at full resolution, download [PHerc0332](https://github.com/HyunsikParker/spanloom/releases/download/v1.0.0/Spanloom-1.0.0-PHerc0332.zip) instead. That scroll has 308 estimated fibers in 350 runs.

Put the scroll ZIP in the repository root. These examples use Python 3.13 and a POSIX shell. After you install NumPy and PyArrow, the reader works offline without a compiler or a CT volume.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
grep '  Spanloom-1.0.0-PHerc0332.zip$' SHA256SUMS | shasum -a 256 -c -
unzip Spanloom-1.0.0-PHerc0332.zip
python -m spanloom inspect Spanloom-1.0.0/PHerc0332.parquet
```

Each row holds one continuous run. Here’s how to read the three runs in the opening view:

```python
from spanloom.library import coords, read_runs

source = "Spanloom-1.0.0/PHerc0332.parquet"
patch = "PHerc0332-x01629-y01287-z05254"
for run in read_runs(source, patch):
    xyz = coords(run)
    print(run["key"], run["level"], xyz.shape, round(run["length_um"], 1))
```

Coordinates are XYZ voxels at the level in the row. Check the scan URL before combining files. The [field guide](FORMAT.md) explains the source indices, width measurements and missing values.

## Take a training crop

Export just the pieces inside a block of the CT array. Use **Z, Y, X** order to match the array. Give the first voxel center, then the number of voxels along each axis.

```sh
python -m spanloom.window Spanloom-1.0.0/PHerc0332.parquet box.npz \
  --start-zyx 4478 1405 1344 --shape-zyx 33 47 65
```

One run passes through this box in 80 pieces. Two cross its boundary. Keeping only pieces with both ends inside would lose those boundary segments. Spanloom clips them at the box faces. Local coordinates start at zero.

```python
import numpy as np

with np.load("box.npz", allow_pickle=False) as box:
    segments = box["segments_zyx"]
    assert segments.shape == (80, 2, 3)
    print(box["keys"][box["run"][0]], segments[0])
```

Treat each pair of endpoints as a segment. Joining consecutive pairs can draw a line across a gap. For many crops, [reuse the index](FORMAT.md#scan-boxes).

## Point collections

```sh
python -m spanloom pcl Spanloom-1.0.0/PHerc0332.parquet panel.json \
  --patch PHerc0332-x01629-y01287-z05254 --min-um 0
vc_object_ingest --db demo.vcobj --author Spanloom --point-collections panel.json --no-progress
```

The first command writes a new JSON file. The optional second command tests the file with the [Vesuvius object tools](SOURCES.md#software) in a fresh scratch database. The points are unbound. For a fit, regenerate the JSON with both `--volume-id` and `--scale-factor` after [matching the scan](FORMAT.md#binding-a-volume).

Without the length override, the exporter keeps runs of at least 500 µm and samples at intervals of at most 150 µm. Each run becomes a separate collection. Two collections may lie on the same turn.

## What the files cover

Of the 29,359 source patches, 29,353 carry a total of 101,264 estimated fiber labels. The other six appear only in the patch index. The observed spans produce 115,450 runs, retaining 99.9961% of the traced length on the flat maps. Overlapping patches can describe the same material. When training, split by scroll or by well-separated regions.

On 360 patches, a straight line between exact endpoints missed the mapped midpoint by 0.169537 voxels RMS. With the stored curve the error fell to 0.000006 voxels. The reference is the midpoint of the flat step mapped through the original mesh. The fiber estimates still come from ATLAS-30K.

[Reproduce the checks](METHOD.md) or [find places to inspect](METHOD.md#coverage) away from the published fiber traces and winding predictions.

## Credits

Qualzz20 released the ATLAS-30K labels under the [MIT license](ATLAS-LICENSE.txt). The [code and converted labels](LICENSE) use the same license. Keep both notices. The scans have [separate terms and credits](SOURCES.md).

OpenAI Codex designed the library and viewer, wrote the code and documentation, ran the conversion and checked the results under the entrant’s direction.
