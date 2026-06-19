from __future__ import annotations

import argparse
import csv
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


DEFAULT_MODEL_ID = "Jordo23/vehicle-classifier"
DEFAULT_CACHE_DIR = Path("tmp/vehicle_body_type_label_cache")
DEFAULT_OUTPUT = Path("configs/vehicle_body_type_labels.csv")
DEFAULT_REVIEW_OUTPUT = Path("configs/vehicle_body_type_labels_review.csv")

BODY_TYPES = {
    "convertible",
    "coupe",
    "hatchback",
    "minivan",
    "motorcycle",
    "pickup",
    "roadster",
    "sedan",
    "suv",
    "truck",
    "van",
    "wagon",
}

BODY_PATTERNS: list[tuple[str, tuple[str, ...]]] = [
    ("roadster", ("ROADSTER",)),
    ("convertible", ("CONVERTIBLE", "CONVERTABLE", "CABRIOLET", "CABRIO", "SPYDER", "SPIDER")),
    ("pickup", ("PICKUP", "PICK UP", "CREW CAB", "EXTENDED CAB", "EXT CAB", "REGULAR CAB", "REG CAB", "QUAD CAB", "CLUB CAB")),
    ("minivan", ("MINIVAN", "MINI VAN", "MPV", "PASSENGER VAN")),
    ("suv", ("SUV", "SPORT UTILITY", "CROSSOVER")),
    ("wagon", ("WAGON", "ESTATE", "AVANT", "SPORTWAGON", "SPORT WAGON", "TOURING WAGON")),
    ("hatchback", ("HATCHBACK", "HATCH", "LIFTBACK")),
    ("coupe", ("COUPE", "COUPÉ", " CPE", "2DR", "2 DR", "2 DOOR")),
    ("sedan", ("SEDAN", "SALOON", "4DR", "4 DR", "4 DOOR")),
    ("van", (" CARGO VAN", " VAN", "VAN ")),
    ("truck", ("TRUCK",)),
    ("motorcycle", ("MOTORCYCLE", "MOTORBIKE")),
]

MODEL_NAME_RULES: list[tuple[str, tuple[str, ...]]] = [
    (
        "pickup",
        (
            "f100",
            "f150",
            "f250",
            "f350",
            "f450",
            "super duty",
            "silverado",
            "sierra",
            "ram 1500",
            "ram 2500",
            "ram 3500",
            "dakota",
            "tacoma",
            "tundra",
            "frontier",
            "ranger",
            "c10",
            "k10",
            "s10",
            "c k1500",
            "cheyenne",
            "el camino",
            "avalanche",
            "cummins",
            "c k2500",
            "c k3500",
            "c20",
            "k20",
            "d100",
            "apache",
            "stepside",
            "ranchero",
            "npr",
            "b2200",
            "b2300",
            "b4000",
            "chevrolet 3100",
            "hilux",
            "w100",
            "comanche",
            "b3000",
            "hardbody",
            "1 ton",
            "c30",
            "scottsdale",
            "d150",
            "powerstroke",
            "caballero",
            "j10",
            "b2000",
            "b2500",
            "b2600",
            "mighty max",
            "nissan 720",
            "d21",
            "t100",
        ),
    ),
    (
        "suv",
        (
            "wrangler",
            "bronco",
            "range rover",
            "rangerover",
            "land cruiser",
            "landcruiser",
            "suburban",
            "tahoe",
            "yukon",
            "blazer",
            "cj5",
            "cj7",
            "hummer",
            "hmmwv",
            "jeep dj",
            "montero",
            "ml320",
            "ml350",
            "mountaineer",
            "outlander sport",
            "stelvio",
            "mdx",
            "rdx",
            "zdx",
            "expedition",
            "explorer",
            "escape",
            "pilot",
            "cr v",
            "crv",
            "rav4",
            "4runner",
            "pathfinder",
            "xterra",
            "cherokee",
            "grand cherokee",
            "liberty",
            "passport",
            "discovery",
            "mariner",
            "cooper countryman",
            "bravada",
            "escalade",
            "crosstrek",
            "durango",
            "ascender",
            "renegade",
            "sorento",
            "sportage",
            "freelander",
            "navigator",
            "gle class",
            "gl450",
            "glk350",
            "r350",
            "ml500",
            "jimmy",
            "qx50",
            "amigo",
            "axiom",
            "rodeo",
            "ml430",
            "rogue sport",
            "samurai",
            "captiva",
            "envoy",
            "hr v",
            "trooper",
            "vehicross",
            "gl550",
            "gla250",
            "armada",
            "highlander",
            "allroad",
            "xc70",
        ),
    ),
    (
        "minivan",
        (
            "sienna",
            "town country",
            "windstar",
            "villager",
            "odyssey",
            "grand caravan",
            "caravan",
            "quest",
            "uplander",
            "silhouette",
            "montana",
            "voyager",
            "freestar",
            "monterey",
        ),
    ),
    (
        "sedan",
        (
            "deville",
            "towncar",
            "town car",
            "grandmarquis",
            "grand marquis",
            "impala",
            "bel air",
            "nova",
            "malibu",
            "intrepid",
            "optima",
            "continental",
            "galant",
            "cutlass",
            "eightyeight",
            "eighty eight",
            "fairlane",
            "galaxie",
            "dart",
            "giulia",
            "rlx",
            " rl",
            " tl",
            "tlx",
            "tsx",
            "vigor",
            "legend",
            "e320",
            "e350",
            "s500",
            "c230",
            "c280",
            "accord",
            "camry",
            "corolla",
            "civic",
            "altima",
            "sentra",
            "maxima",
            "taurus",
            "focus sedan",
            "fusion",
            "sonata",
            "elantra",
            "passat",
            "jetta",
            "crown victoria",
            "fleetwood",
            "benz 300d",
            "benz c300",
            "benz e300",
            "benz s430",
            "benz s550",
            "benz s320",
            "benz s420",
            "benz s600",
            "benz c240",
            "benz c250",
            "benz c320",
            "benz c350",
            "benz e430",
            "benz e500",
            "sable",
            "ninetyeight",
            "ninety eight",
            "chevrolet 210",
            "caprice",
            "deluxe",
            "falcon",
            "maverick",
            "clarity",
            "diamante",
            "lacrosse",
            "lesabre",
            "regal",
            "special",
            "classic",
            "milan",
            "forenza",
            "quattroporte",
            "325i",
            "328xi",
            "cadillac cts",
            "dynasty",
            "grand torino",
            "tracer",
            "fury",
            "grandprix",
            "grand prix",
            "skylark",
            "catalina",
            "electra",
            "valiant",
            "lemans",
            "3series",
            "525i",
            "740i",
            "760i",
            "chrysler 300",
            "avenger",
            "coronet",
            "monaco",
            "azera",
            "ghibli",
            "benz 240d",
            "benz c220",
            "benz ce300",
            "benz e420",
            "montego",
            "bonneville",
            "pontiac g6",
            "panamera",
            "mirai",
            "rambler",
            "320i",
            "328i",
            "335xi",
            "528xi",
            "7series",
            "bmw e30",
            "bmw e36",
            "wildcat",
            "seville",
            "stylemaster",
            "imperial",
            "new yorker",
            "newport",
            "contour",
            "commodore",
            "infiniti g37",
            "i30",
            "sephia",
            "spectra",
            "gs300",
            "l200",
            "model s",
            "s40",
            "s70",
        ),
    ),
    (
        "coupe",
        (
            "corvette",
            "camaro",
            "montecarlo",
            "monte carlo",
            "thunderbird",
            "charger",
            "mustang",
            "beetle",
            "bug",
            "amx",
            "javelin",
            "cougar",
            "gto",
            "firebird",
            "transam",
            "trans am",
            "eclipse",
            "nsx",
            "4c",
            "db11",
            "challenger",
            "cuda",
            "sl500",
            "riviere",
            "riviera",
            "eldorado",
            "chevelle",
            "sc300",
            "3000gt",
            "clk320",
            "clk350",
            "clk430",
            "clk500",
            "clk55",
            "cl500",
            "cls550",
            "capri",
            "porsche 928",
            "mr2",
            "supra",
            "rx7",
            "plymouth duster",
            "buick gs",
            "roadrunner",
            "road runner",
            "porsche 944",
            "karmannghia",
            "karmann ghia",
            "bmw i8",
            "635csi",
            "bmw m3",
            "viper",
            "fiero",
            "celica",
            "bradley gt",
            "corvair",
            "cordoba",
            "488 gtb",
            "sc400",
            "mark iv",
            "mark v",
            "amg gt",
            "porsche 911",
            "porsche 914",
            "oldsmobile 442",
            "plymouth gtx",
            "satellite",
            "skyline",
        ),
    ),
    (
        "roadster",
        (
            "mx5 miata",
            "mx 5 miata",
            "mx 5",
            "miata",
            "spider",
            "spyder",
            "slk230",
            "slk320",
            "sl380",
            "sl560",
            "mg midget",
            "cascada",
            "triumph spitfire",
            "triumph tr",
            "benz sl300",
            "benz sl450",
            "slk280",
            "slk350",
            "benz sl320",
            "benz sl550",
            "benz sl600",
        ),
    ),
    (
        "hatchback",
        (
            "soul",
            "scion",
            "fit",
            "yaris",
            "golf",
            "rabbit",
            "matrix",
            "prius",
            "neon",
            "vega",
            "fiat five hundred",
            "fiat 500e",
            "mirage",
            "gti",
            "honda insight",
            "prizm",
            "reno",
            "bolt ev",
            "metro",
            "versa",
            "vibe",
            "volvo v40",
            "r32",
            "squareback",
            "volvo 240",
        ),
    ),
    (
        "wagon",
        (
            "flex",
            "outback",
            "forester",
            "sportwagon",
            "sport wagon",
            "wagon",
            "clubman",
        ),
    ),
    (
        "van",
        (
            "e350",
            "express",
            "econoline",
            "sprinter",
            "transit",
            "e450",
            "savana",
            "volkswagen bus",
            "venture",
            "delica",
        ),
    ),
    (
        "truck",
        (
            "isuzu npr",
            "volvo vnl",
            "ram 5500",
            "gmc c7500",
            "mitsubishi fuso",
        ),
    ),
    (
        "motorcycle",
        (
            "suzuki boulevard",
        ),
    ),
]


def normalize_text(value: str) -> str:
    value = value.lower()
    value = value.replace("&", " and ")
    value = re.sub(r"[^a-z0-9]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def compact_model_key(make: str, model: str) -> str:
    return f"{normalize_text(make)}::{normalize_text(model)}"


def extract_year(class_name: str) -> int | None:
    match = re.search(r"\b(19\d{2}|20\d{2})\b", class_name)
    return int(match.group(1)) if match else None


def body_type_from_text(raw_text: str) -> str | None:
    text = f" {raw_text.upper()} "
    for body_type, patterns in BODY_PATTERNS:
        if any(pattern in text for pattern in patterns):
            return body_type
    return None


def body_type_from_model_name(make: str, model: str) -> str | None:
    text = f" {normalize_text(make)} {normalize_text(model)} "
    compact = re.sub(r"[^a-z0-9]", "", text)
    for body_type, patterns in MODEL_NAME_RULES:
        for pattern in patterns:
            normalized_pattern = normalize_text(pattern)
            compact_pattern = re.sub(r"[^a-z0-9]", "", normalized_pattern)
            if f" {normalized_pattern} " in text or (compact_pattern and compact_pattern in compact):
                return body_type
    return None


def model_matches(query_model: str, candidate_model: str) -> bool:
    query = normalize_text(query_model)
    candidate = normalize_text(candidate_model)
    if not query or not candidate:
        return False
    query_compact = re.sub(r"[^a-z0-9]", "", query)
    candidate_compact = re.sub(r"[^a-z0-9]", "", candidate)
    if query_compact and query_compact in candidate_compact:
        return True
    if query in candidate.split(" / ")[0] or candidate.startswith(query):
        return True
    query_tokens = query.split()
    candidate_tokens = candidate.split()
    if not query_tokens:
        return False
    cursor = 0
    for token in candidate_tokens:
        if cursor < len(query_tokens) and token == query_tokens[cursor]:
            cursor += 1
    return cursor == len(query_tokens)


def read_class_mapping(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    required = {"global_class_id", "class_name", "make", "model"}
    missing = required - set(rows[0].keys() if rows else [])
    if missing:
        msg = f"class mapping missing fields: {sorted(missing)}"
        raise ValueError(msg)
    return rows


def resolve_hf_class_mapping(model_id: str) -> Path:
    try:
        from huggingface_hub import snapshot_download
    except ModuleNotFoundError as exc:
        msg = "huggingface_hub is required to locate the vehicle classifier mapping."
        raise RuntimeError(msg) from exc
    snapshot_dir = Path(snapshot_download(model_id, local_files_only=True))
    class_mapping = snapshot_dir / "class_mapping.csv"
    if not class_mapping.exists():
        msg = f"class_mapping.csv not found in {snapshot_dir}"
        raise FileNotFoundError(msg)
    return class_mapping


def load_overrides(path: Path | None) -> dict[str, str]:
    if path is None or not path.exists():
        return {}
    overrides: dict[str, str] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            body_type = normalize_text(row.get("body_type", ""))
            if body_type not in BODY_TYPES:
                continue
            overrides[compact_model_key(row.get("make", ""), row.get("model", ""))] = body_type
    return overrides


def fetch_json(url: str, *, timeout: float = 20.0, retries: int = 4) -> dict[str, Any]:
    last_error: Exception | None = None
    for attempt in range(retries):
        request = urllib.request.Request(
            url,
            headers={"User-Agent": "5g-guvenlik-vehicle-body-labeler/0.1"},
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            last_error = exc
            if exc.code in {429, 500, 502, 503, 504}:
                time.sleep(2.0 * (attempt + 1))
                continue
            raise
        except (urllib.error.URLError, TimeoutError) as exc:
            last_error = exc
            time.sleep(1.5 * (attempt + 1))
    msg = f"failed to fetch {url}: {last_error}"
    raise RuntimeError(msg)


def fetch_nhtsa_cvs(make: str, year: int, cache_dir: Path, *, sleep_s: float, allow_network: bool) -> dict[str, Any]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_name = f"{normalize_text(make).replace(' ', '_')}_{year}.json"
    cache_path = cache_dir / cache_name
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))
    if not allow_network:
        msg = f"NHTSA cache missing for {make} {year}: {cache_path}"
        raise RuntimeError(msg)
    params = urllib.parse.urlencode(
        {
            "year": str(year),
            "make": make,
            "format": "json",
        }
    )
    url = f"https://vpic.nhtsa.dot.gov/api/vehicles/GetCanadianVehicleSpecifications/?{params}"
    data = fetch_json(url)
    cache_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    if sleep_s > 0:
        time.sleep(sleep_s)
    return data


def spec_value(specs: list[dict[str, str]], name: str) -> str | None:
    for item in specs:
        if item.get("Name") == name:
            return item.get("Value")
    return None


def nhtsa_candidates(data: dict[str, Any]) -> list[str]:
    values: list[str] = []
    for result in data.get("Results") or []:
        specs = result.get("Specs") or []
        model = spec_value(specs, "Model")
        if model:
            values.append(str(model))
    return values


def label_rows(
    rows: list[dict[str, str]],
    *,
    cache_dir: Path,
    overrides: dict[str, str],
    sleep_s: float,
    limit_make_years: int | None,
    allow_network: bool,
) -> tuple[list[dict[str, str]], list[dict[str, str]], Counter[str]]:
    make_years: dict[tuple[str, int], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        year = extract_year(row["class_name"])
        if year is not None and year >= 1971:
            make_years[(row["make"], year)].append(row)

    nhtsa_by_make_year: dict[tuple[str, int], list[str]] = {}
    for index, ((make, year), _group) in enumerate(sorted(make_years.items()), start=1):
        if limit_make_years is not None and index > limit_make_years:
            break
        try:
            data = fetch_nhtsa_cvs(make, year, cache_dir / "nhtsa_cvs", sleep_s=sleep_s, allow_network=allow_network)
            nhtsa_by_make_year[(make, year)] = nhtsa_candidates(data)
        except Exception as exc:  # noqa: BLE001 - keep producing review rows
            nhtsa_by_make_year[(make, year)] = [f"FETCH_ERROR: {exc}"]

    labeled: list[dict[str, str]] = []
    review_by_model: dict[str, dict[str, str]] = {}
    counts: Counter[str] = Counter()
    for row in rows:
        make = row["make"]
        model = row["model"]
        year = extract_year(row["class_name"])
        body_type: str | None = None
        source = ""
        raw_source = ""
        confidence = "0.00"
        override = overrides.get(compact_model_key(make, model))
        if override:
            body_type = override
            source = "manual_override"
            raw_source = override
            confidence = "1.00"
        if body_type is None and year is not None:
            candidates = nhtsa_by_make_year.get((make, year), [])
            matched = [
                candidate
                for candidate in candidates
                if not candidate.startswith("FETCH_ERROR:")
                and model_matches(model, candidate)
            ]
            candidate_types = Counter(
                body_type_from_text(candidate)
                for candidate in matched
                if body_type_from_text(candidate) is not None
            )
            if candidate_types:
                body_type, hits = candidate_types.most_common(1)[0]
                source = "nhtsa_cvs"
                raw_source = " | ".join(matched[:5])
                confidence = f"{min(0.98, 0.70 + (0.07 * hits)):.2f}"
        if body_type is None:
            body_type = body_type_from_text(row["class_name"])
            if body_type is not None:
                source = "class_name_keyword"
                raw_source = row["class_name"]
                confidence = "0.78"
        if body_type is None:
            body_type = body_type_from_model_name(make, model)
            if body_type is not None:
                source = "model_name_rule"
                raw_source = f"{make} {model}"
                confidence = "0.62"

        output_row = {
            "global_class_id": row["global_class_id"],
            "class_name": row["class_name"],
            "make": make,
            "model": model,
            "model_year": str(year or ""),
            "body_type": body_type or "",
            "source": source,
            "confidence": confidence if body_type else "0.00",
            "raw_source": raw_source,
        }
        labeled.append(output_row)
        counts[body_type or "unlabeled"] += 1
        if body_type is None:
            review_key = compact_model_key(make, model)
            review_by_model.setdefault(
                review_key,
                {
                    "make": make,
                    "model": model,
                    "rows": "0",
                    "years": "",
                    "sample_class_names": "",
                    "suggested_body_type": "",
                    "notes": "",
                },
            )
            review = review_by_model[review_key]
            years = {item for item in review["years"].split("|") if item}
            if year is not None:
                years.add(str(year))
            samples = {item for item in review["sample_class_names"].split("|") if item}
            samples.add(row["class_name"])
            review["rows"] = str(int(review["rows"]) + 1)
            review["years"] = "|".join(sorted(years))
            review["sample_class_names"] = "|".join(sorted(samples)[:5])
    return labeled, sorted(review_by_model.values(), key=lambda item: (item["make"], item["model"])), counts


def write_csv(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build class-id to body-type labels for Jordo23 vehicle-classifier.")
    parser.add_argument("--class-mapping", type=Path)
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--review-output", type=Path, default=DEFAULT_REVIEW_OUTPUT)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--overrides", type=Path, default=Path("configs/vehicle_body_type_overrides.csv"))
    parser.add_argument("--sleep", type=float, default=0.25)
    parser.add_argument("--limit-make-years", type=int)
    parser.add_argument("--no-network", action="store_true", help="Only use cached NHTSA responses and local rules.")
    parser.add_argument("--require-complete", action="store_true", help="Exit non-zero if any class remains unlabeled.")
    args = parser.parse_args()

    class_mapping = args.class_mapping or resolve_hf_class_mapping(args.model_id)
    rows = read_class_mapping(class_mapping)
    overrides = load_overrides(args.overrides)
    labeled, review, counts = label_rows(
        rows,
        cache_dir=args.cache_dir,
        overrides=overrides,
        sleep_s=args.sleep,
        limit_make_years=args.limit_make_years,
        allow_network=not args.no_network,
    )
    write_csv(
        args.output,
        labeled,
        [
            "global_class_id",
            "class_name",
            "make",
            "model",
            "model_year",
            "body_type",
            "source",
            "confidence",
            "raw_source",
        ],
    )
    write_csv(
        args.review_output,
        review,
        ["make", "model", "rows", "years", "sample_class_names", "suggested_body_type", "notes"],
    )
    print(f"class_mapping: {class_mapping}")
    print(f"wrote: {args.output}")
    print(f"wrote: {args.review_output}")
    print(f"total rows: {len(labeled)}")
    for label, count in counts.most_common():
        print(f"{label}: {count}")
    if args.require_complete and counts.get("unlabeled", 0):
        raise SystemExit(f"{counts['unlabeled']} classes remain unlabeled; see {args.review_output}")


if __name__ == "__main__":
    main()
