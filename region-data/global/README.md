# Global catalog and model mappings

Global is an analysis scope independent of the installation region. This directory
contains catalog data only. Use `hawkears analyze --scope global` to select it.

## Catalog

`classes.csv` follows BirdNET+ V3.0 Preview 3.1 output order, including non-birds.
Use `Code` (BN- followed by the BirdNET label ID) for joins. The zero-based
`BirdNETIndex` selects a score column in this specific release. Common names
are not unique. The first five columns follow the Canadian layout. AltName is
the source scientific name. AltCode is an optional eBird 2025 code from a unique
scientific-name match among rows classified as birds. Dir is unused.

### English names

`Name` is the English display label shared by the CLI and GUI. Keep
`AltName`, `Code`, `AltCode` and the model indices unchanged when editing it.
HawkEars appends the BirdNET ID in brackets to duplicate names at load time.
Use the scientific name as a fallback when no reliable English name is available.

The December 2026 name review used Canadian catalog matches (including Moose),
eBird 2021, 2024 and 2025 names, and earlier BirdNET labels. Most other
additions came from the [iNaturalist taxonomy archive](https://www.inaturalist.org/taxa/inaturalist-taxonomy.dwca.zip)
of December 1, 2026, matching scientific name and taxonomic class.
Additional names came from [GBIF](https://www.gbif.org/species/search),
the Australian Museum's [FrogID](https://www.frogid.net.au/frogs/),
[Amphibian Species of the World](https://amphibiansoftheworld.amnh.org/)
and individual taxonomic records. Capitalize the main words of English
names while preserving possessives and hyphenated modifiers. When updating
BirdNET, carry these edits forward only after checking the ID and scientific
name against the new release.

### Taxonomic groups

Class and Order preserve the supplied metadata, including apparent conflicts
with eBird for Anarhynchus montanus and A. pallidus (Insecta / Diptera),
Microtarsus urostictus (Insecta / Hemiptera) and Corvus celebensis
(Mammalia / Artiodactyla). Do not infer all bird coverage from Class alone.

## BirdCODE

`birdcode-mapping.json` pins both source label files by SHA-256. Its classes
object is keyed by Code and uses the BriteKit direct and maximum mappings. Use the
full 9,422-label head. A disabled entry has no BirdCODE coverage. Never use
review_candidates as inference labels or count absent scores as zero votes.
Black-eared Catbird (BN-427) takes the maximum BirdCODE score each frame
across Black-eared, Huon and Northern Catbirds.

| BirdCODE labels | Enabled | Held for review | No candidate |
|---|---:|---:|---:|
| Scientific name present in BirdNET | 8,117 | 0 | 0 |
| Scientific name absent from BirdNET | 812 | 0 | 493 |

The crosswalk used the installed BirdCODE labels, the development
birdcode_classes.csv for English names and eBird codes, avex eBird
snapshots from 2021 and 2025, and the BriteKit eBird 2024 species table.
The BirdNET and BirdCODE release identifiers are in the mapping.

- `birdcode-aliases.csv` lists the 812 enabled non-exact labels. Evidence includes
  eBird edition and code, matching English names after punctuation, accent
  and spelling normalization, or individually selected historical genus changes.
  These are proposed correspondences, not a complete taxonomic authority.
- The 20 best-guess assignments in version 11 are enabled and marked in
  `provisional_labels` and the aliases table. When a target already has a
  BirdCODE score, use the framewise maximum. Only the listed additions are
  provisional. For Coracina holopolia, the scientific name points to
  [Edolisoma holopolium](https://avibase.bsc-eoc.org/species.jsp?avibaseid=6BAF8C7A)
  despite the conflicting English name in the local source.
- `birdcode-review.csv` has no outstanding candidates. All exact matches use
  the identical scientific name even when an alternate common name is closer.
- `birdcode-unmatched.csv` lists 493 labels with no defensible candidate
  from these sources. This does not establish biological absence.

When changing a decision, update the mapping and audit tables together and
increment mapping_version. Keep each source label assigned at most once.

## HawkEars

`hawkears-mapping.json` maps the Canadian 2.4 ensemble into global output
order. The keys are global codes. Each enabled entry takes one HawkEars
`Code` in `labels`. Resolve it against the active checkpoint by code.
Disabled entries contribute no HawkEars vote.

Of 435 source classes, 415 match by scientific name and 12 use the Canadian
BirdNET aliases. For ABOW, AGOS, HERG, NHWR, WHIM and YEWA, the Canadian
mapping combines two BirdNET outputs. In the reverse direction only the
scientific-name match receives a HawkEars score.

SQRL-FLY contributes only to Southern Flying Squirrel (BN-7092) as a proxy.
Northern Flying Squirrel calls can also trigger this HawkEars class.

Rooster contributes to Red Junglefowl and Speech to Human vocal as proxies.
The five remaining codes in `unmapped_sources` lack matching labels.
