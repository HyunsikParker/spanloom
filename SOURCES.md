# Sources and reuse

## Labels

The lines, grids, width estimates and patch IDs come from Qualzz20’s [ATLAS-30K](https://huggingface.co/datasets/Qualzz20/ATLAS-30K/tree/b1761069bea4b9aa3fe8f788c8417e5dd18b7fed), revision `b1761069bea4b9aa3fe8f788c8417e5dd18b7fed`. Spanloom uses the [surface table](surfaces.json) only. The [dataset card](https://huggingface.co/datasets/Qualzz20/ATLAS-30K/blob/b1761069bea4b9aa3fe8f788c8417e5dd18b7fed/README.md) explains how the labels were estimated and the spatial limits of that release.

Spanloom maps the observed spans to scan coordinates, measures transverse paths, preserves breaks and records each piece’s source position. The viewer draws the surface and traces from the labels alone. Each sample ZIP contains points from the patch on screen. The Parquet files hold the full curves.

The original labels carry the [ATLAS license](ATLAS-LICENSE.txt). The software, figures and converted labels carry the [Spanloom license](LICENSE). Keep the two MIT notices with copies. The [source note](NOTICE.txt) gives provenance. The volume URLs identify coordinate systems. Separate terms cover the scans.

## Scan credits

Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone, Paul Henderson, Hendrik Schilling, Forrest McDonald, David Josey, Youssef Nader, C. Seth Parker, W. Brent Seales. [Vesuvius Challenge – CT Scans of Herculaneum Papyri](https://scrollprize.org/data). Vesuvius Challenge.

The ATLAS card identifies Forrest McDonald’s [Volcomp distribution](https://dl.ash2txt.org/community-uploads/forrest/volcomp/PHerc1756p/volumes/) as the reference for PHerc1756p. Before using CT data, check the [citation instructions](https://scrollprize.org/data), [open data license](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/LICENSE.txt) and the terms for the server hosting that volume.

The [EduceLab-Scrolls citation](https://doi.org/10.48550/arXiv.2304.02084) applies to the legacy data described on the portal: Parsons, S., Parker, C. S., Chapman, C., Hayashida, M., and Seales, W. B. (2023). *EduceLab-Scrolls: Verifiable Recovery of Text from Herculaneum Papyri using X-ray CT.* This release uses surface labels and includes no CT volumes.

## Comparison inputs

The [coverage check](METHOD.md#coverage) starts after the label conversion and uses the public files below. The [manifest](benchmarks/references.json) records file sizes, hashes and directory positions. Spanloom distributes aggregate results and replay code. The source files and the optional point selections stay local.

- PHercParis4, acquisition `20260411134726`: [input notes](https://scrollprize.org/data/datasets/spiral-input-PHercParis4-README.md), [evaluation lines](https://dl.ash2txt.org/datasets/spiral_datasets/PHercParis4/eval_fibers/) and [winding predictions](https://dl.ash2txt.org/datasets/spiral_datasets/PHercParis4/winding_inference/). Use the archived [prediction manifest](https://dl.ash2txt.org/datasets/spiral_datasets/PHercParis4/winding_inference/manifest.json) to interpret the crossing coordinates. The comparison reads the saved output of the [winding model](https://huggingface.co/scrollprize/winding_surface_model).
- PHerc0332, acquisition `20251211183505`: [input notes](https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505/README.md) and [manual hub traces](https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505/fibers/manual/hub_fibers_266/).

The [Vesuvius Challenge data server terms](https://dl.ash2txt.org/LICENSE.txt) apply to the comparison downloads. See the project’s [winding annotation problem](https://scrollprize.org/open_problems/winding_annotations) for the role of these inputs in fitting a surface.

## Software

The point collection test uses [ScrollPrize/villa](https://github.com/ScrollPrize/villa/tree/9ee16ebed686ee367225fb700c64758f603a9459/vc_object_store) at `9ee16ebed686ee367225fb700c64758f603a9459`. The [frame reader](https://github.com/ScrollPrize/villa/blob/9ee16ebed686ee367225fb700c64758f603a9459/spiral-fitting/object_store_inputs.py) defines the coordinate scale. To test point collections, build the upstream programs separately.

To repeat the native check, install the build dependencies listed in that revision and run these commands from its root:

```sh
cmake -S vc_object_store -B build -DCMAKE_BUILD_TYPE=Release \
  -DVC_OBJECT_STORE_BUILD_ADAPTERS=ON -DVC_OBJECT_STORE_BUILD_TOOLS=ON \
  -DVC_OBJECT_STORE_BUILD_LINKING=OFF -DVC_OBJECT_STORE_BUILD_SERVER=OFF \
  -DVC_OBJECT_STORE_BUILD_TESTS=OFF -DVC_OBJECT_STORE_WITH_CUDA=OFF \
  -DVC_OBJECT_STORE_WITH_LEMON=OFF
cmake --build build --target vc_object_ingest vc_object_export
```

Pass the absolute path to `build/bin` to [check_villa.py](check_villa.py) in the Spanloom checkout. The label reader and box exporter work independently of these programs.

## Authorship

HyunsikParker set the project brief. OpenAI Codex designed the conversion, wrote the software, viewer and documentation, ran the experiments and checked the release files. The original labels, scans, reference lines and model predictions come from the sources above.
