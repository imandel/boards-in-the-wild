# Licensing of Boards in the Wild

This dataset has a **mixed-license structure**.

1. **Our contributions — CC BY 4.0.** All metadata, provenance records, annotations,
   mappings (homographies, board polygons, transforms), component-level labels, evaluation
   labels and other code-generated tables in `data/` are licensed under the Creative
   Commons Attribution 4.0 International License
   (<https://creativecommons.org/licenses/by/4.0/>). Please cite the paper (see README).

2. **Mirrored CAD files keep their own licenses.** Files under `mirror/` are third-party
   designs redistributed under their recorded licenses or source terms. The applicable
   license expression(s), attribution, source records and retrieval date of every hosted
   file are listed in `data/mirror_files.parquet` (and per source location in
   `data/cad_files.parquet`). Their use is governed by those terms, not by CC BY 4.0.

3. **Derived files follow their source.** Normalized KiCad files (`mirror/normalized/`) and
   full pad/net/copper geometry derived from a mirrored design follow that design's
   license, including share-alike obligations (e.g. CC BY-SA, GPL, CERN-OHL-S).

4. **Not hosted.** Photographs and CAD files whose recorded terms do not permit
   redistribution are not included; the dataset records only their locators, hashes,
   sizes and retrieval recipes. Their rights remain with their owners.

Trademarks and product names belong to their owners. Mirror eligibility follows a frozen
release policy and is not legal advice. Takedown requests: **im334@cornell.edu**.
